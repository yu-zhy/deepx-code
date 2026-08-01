package agent

import (
	"fmt"
	"io"
	"math"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"

	ort "github.com/getcharzp/onnxruntime_purego"
)

// onnxEmbedder 使用 ONNX Sentence Embeddings 模型生成语义向量。
// 模型: all-MiniLM-L6-v2 (384维), 首次使用从 HuggingFace 下载。
type onnxEmbedder struct {
	mu      sync.Mutex
	session *ort.Session
	vocab   map[string]int32 // WordPiece 词汇表
	ready   bool
}

// DefaultONNXModelURL 默认 ONNX 模型下载地址(HuggingFace 镜像, 国内可用)。
const DefaultONNXModelURL = "https://hf-mirror.com/sentence-transformers/all-MiniLM-L6-v2/resolve/main/onnx/model.onnx"

// DefaultONNXVocabURL 默认词汇表下载地址(HuggingFace 镜像, 国内可用)。
const DefaultONNXVocabURL = "https://hf-mirror.com/sentence-transformers/all-MiniLM-L6-v2/resolve/main/vocab.txt"

const onnxModelFile = "embedder_model.onnx"
const onnxVocabFile = "embedder_vocab.txt"

func newONNXEmbedder(cacheDir string) (*onnxEmbedder, error) {
	if err := os.MkdirAll(cacheDir, 0700); err != nil {
		return nil, err
	}
	modelPath := filepath.Join(cacheDir, onnxModelFile)
	vocabPath := filepath.Join(cacheDir, onnxVocabFile)

	// 下载模型
	if _, err := os.Stat(modelPath); os.IsNotExist(err) {
		if err := downloadFileHTTP(DefaultONNXModelURL, modelPath); err != nil {
			return nil, fmt.Errorf("下载 ONNX 模型失败: %w", err)
		}
	}
	// 下载词汇表
	if _, err := os.Stat(vocabPath); os.IsNotExist(err) {
		if err := downloadFileHTTP(DefaultONNXVocabURL, vocabPath); err != nil {
			return nil, fmt.Errorf("下载词汇表失败: %w", err)
		}
	}

	// 加载词汇表
	e := &onnxEmbedder{}
	if err := e.loadVocab(vocabPath); err != nil {
		return nil, fmt.Errorf("加载词汇表失败: %w", err)
	}

	// 获取共享 ONNX Runtime 引擎
	engine, err := GetORTEngine(cacheDir)
	if err != nil {
		return nil, fmt.Errorf("ONNX Runtime 不可用: %w", err)
	}

	// 创建推理会话(单线程即可, 向量化很快)
	session, err := engine.NewSession(modelPath, 1)
	if err != nil {
		return nil, fmt.Errorf("创建 ONNX 会话失败: %w", err)
	}
	e.session = session
	e.ready = true
	return e, nil
}

// loadVocab 加载 WordPiece 词汇表。
func (e *onnxEmbedder) loadVocab(path string) error {
	data, err := os.ReadFile(path)
	if err != nil {
		return err
	}
	lines := strings.Split(string(data), "\n")
	e.vocab = make(map[string]int32, len(lines))
	for i, line := range lines {
		line = strings.TrimSpace(line)
		if line == "" {
			continue
		}
		e.vocab[line] = int32(i)
	}
	return nil
}

// Embed 生成文本的语义向量(384维, 归一化)。
func (e *onnxEmbedder) Embed(text string) map[string]float64 {
	if !e.ready || e.session == nil {
		return nil
	}
	if text == "" {
		return nil
	}

	e.mu.Lock()
	defer e.mu.Unlock()

	// 分词: 转换为 token IDs + attention mask
	inputIDs, attentionMask := e.tokenize(text)
	if len(inputIDs) == 0 {
		return nil
	}

	// 构造输入张量
	inputTensor, err := ort.NewTensor([]int64{1, int64(len(inputIDs))}, inputIDs)
	if err != nil {
		return nil
	}
	defer inputTensor.Destroy()

	maskTensor, err := ort.NewTensor([]int64{1, int64(len(attentionMask))}, attentionMask)
	if err != nil {
		return nil
	}
	defer maskTensor.Destroy()

	// ONNX 推理
	outputs, err := e.session.Run(map[string]*ort.Value{
		"input_ids":      inputTensor,
		"attention_mask": maskTensor,
	})
	if err != nil || len(outputs) == 0 {
		return nil
	}
	// 获取输出(模型输出名通常为 "sentence_embedding")
	var outVal *ort.Value
	for _, v := range outputs {
		outVal = v
		break
	}
	defer outVal.Destroy()

	// 提取向量, 384维 float32
	raw, err := ort.GetTensorData[float32](outVal)
	if err != nil {
		return nil
	}

	// 转换为 float64 并归一化
	vec := make(map[string]float64, 384)
	var norm float64
	for i, v := range raw {
		vec[fmt.Sprintf("d%d", i)] = float64(v)
		norm += float64(v) * float64(v)
	}
	norm = math.Sqrt(norm)
	if norm > 0 {
		for k := range vec {
			vec[k] /= norm
		}
	}
	return vec
}

func (e *onnxEmbedder) Name() string { return "onnx(all-MiniLM-L6-v2)" }

// tokenize 将文本转换为 token IDs 和 attention mask。
// 使用 WordPiece 分词算法(与 BERT 兼容)。
func (e *onnxEmbedder) tokenize(text string) ([]int64, []int64) {
	const maxLen = 128
	ids := make([]int64, 0, maxLen+2)
	mask := make([]int64, 0, maxLen+2)

	// [CLS] token (id=101 in BERT vocab)
	ids = append(ids, 101)
	mask = append(mask, 1)

	// 对文本进行分词
	runes := []rune(text)
	i := 0
	for i < len(runes) && len(ids) < maxLen {
		r := runes[i]
		if isCJK(r) {
			// CJK: 每个字符单独查找词汇表
			tok := strings.ToLower(string(r))
			if id, ok := e.vocab[tok]; ok {
				ids = append(ids, int64(id))
			} else {
				ids = append(ids, 100) // [UNK]
			}
			mask = append(mask, 1)
			i++
		} else if isLetterOrDigit(r) {
			// 英文单词: 累积到空格或标点
			var buf strings.Builder
			for i < len(runes) && isLetterOrDigit(runes[i]) {
				buf.WriteRune(runes[i])
				i++
			}
			word := strings.ToLower(buf.String())
			subIDs := e.wordpiece(word)
			ids = append(ids, subIDs...)
			for range subIDs {
				mask = append(mask, 1)
			}
		} else {
			i++
		}
	}

	// [SEP] token (id=102)
	ids = append(ids, 102)
	mask = append(mask, 1)

	return ids, mask
}

// wordpiece 将英文单词切分为子词。
func (e *onnxEmbedder) wordpiece(word string) []int64 {
	if len(word) == 0 {
		return nil
	}
	var ids []int64
	start := 0
	runes := []rune(word)
	for start < len(runes) {
		end := len(runes)
		found := false
		for end > start {
			sub := string(runes[start:end])
			if start > 0 {
				sub = "##" + sub
			}
			if id, ok := e.vocab[sub]; ok {
				ids = append(ids, int64(id))
				start = end
				found = true
				break
			}
			end--
		}
		if !found {
			ids = append(ids, 100) // [UNK]
			start++
		}
	}
	return ids
}

func downloadFileHTTP(url, path string) error {
	resp, err := (&http.Client{Timeout: 30 * time.Second}).Get(url)
	if err != nil {
		return fmt.Errorf("无法下载 %s: %w", url, err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("下载返回 %s", resp.Status)
	}
	tmpPath := path + ".tmp"
	f, err := os.Create(tmpPath)
	if err != nil {
		return err
	}
	defer f.Close()
	if _, err := io.Copy(f, io.LimitReader(resp.Body, 200<<20)); err != nil {
		os.Remove(tmpPath)
		return err
	}
	f.Close()
	return os.Rename(tmpPath, path)
}
