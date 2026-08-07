package router

import (
	"deepx/agent"
)

// Router 是模型路由的入口，组合语义匹配和反馈学习。
type Router struct {
	matcher *SemanticMatcher
	tg      *agent.TopicGraph
}

// NewRouter 创建路由实例。
// tg 为 nil 时退化为纯关键词路由（由调用方处理）。
func NewRouter(tg *agent.TopicGraph) *Router {
	if tg == nil {
		return nil
	}
	return &Router{
		matcher: NewSemanticMatcher(tg.Embedder()),
		tg:      tg,
	}
}

// Decide 决定路由策略。
// 每轮消息都走语义分析，不做上下文短路。
// 决策顺序: 语义匹配 → 长度启发 → 默认。
func (r *Router) Decide(text string) RouteDecision {
	// 1. 语义匹配 (ONNX 可用时)
	if r.matcher != nil && r.matcher.HasEmbedder() {
		if d := r.matcher.Match(text); d != nil {
			return *d
		}
	}

	// 2. 长度启发
	if len([]rune(text)) > 500 {
		return RouteDecision{Role: "pro", Source: "length", Trace: "超长消息"}
	}

	// 3. 默认
	return RouteDecision{Role: "flash", Source: "fallback", Trace: "默认"}
}