import { FormEvent, useEffect, useMemo, useState } from "react";
import { api, ChatResponse } from "./api";

type Message = { role: "user" | "assistant"; text: string; meta?: ChatResponse };
const sessionId = `web-${crypto.randomUUID()}`;

export default function App() {
  const [messages, setMessages] = useState<Message[]>([{ role: "assistant", text: "你好，我可以查询订单物流、说明退款规则，并协助创建技术支持工单。" }]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [status, setStatus] = useState<Record<string, string>>({});
  const [metrics, setMetrics] = useState<Record<string, number>>({});
  const latest = useMemo(() => [...messages].reverse().find((message) => message.meta)?.meta, [messages]);

  useEffect(() => { void Promise.all([api.status(), api.evaluation()]).then(([rag, evaluation]) => { setStatus({ ...rag.retrieval, memory: rag.memory }); setMetrics(evaluation.metrics); }).catch(() => undefined); }, []);

  const submit = async (event: FormEvent) => {
    event.preventDefault();
    const question = input.trim();
    if (!question || loading) return;
    setInput(""); setLoading(true); setMessages((items) => [...items, { role: "user", text: question }]);
    try {
      const response = await api.chat(sessionId, question);
      setMessages((items) => [...items, { role: "assistant", text: response.reply, meta: response }]);
    } catch (error) { setMessages((items) => [...items, { role: "assistant", text: error instanceof Error ? error.message : "服务暂不可用" }]); }
    finally { setLoading(false); }
  };

  return <main className="layout">
    <aside><p className="eyebrow">SUPERVISOR DAG</p><h1>客服 Agent<br />控制台</h1><p className="muted">主从编排 · 混合 RAG · 结构化校验</p>
      <section><h2>运行状态</h2>{Object.entries(status).map(([key, value]) => <div className="metric" key={key}><span>{key}</span><strong>{value}</strong></div>)}</section>
      <section><h2>检索测评</h2>{Object.entries(metrics).map(([key, value]) => <div className="metric" key={key}><span>{key}</span><strong>{(value * 100).toFixed(1)}%</strong></div>)}</section>
    </aside>
    <section className="chat"><header><div><p className="eyebrow">SESSION ACTIVE</p><h2>智能客服会话</h2></div><span className="badge">{latest?.agent ?? "router"}</span></header>
      <div className="messages">{messages.map((message, index) => <article className={`message ${message.role}`} key={index}><p>{message.text}</p>{message.meta && <small>意图：{message.meta.intent}　轮次：{message.meta.rounds}　终态：{message.meta.termination_reason}　轨迹：{message.meta.trace.join(" → ")}</small>}</article>)}{loading && <article className="message assistant"><p>Supervisor 正在调度受限 Worker…</p></article>}</div>
      {latest && <details><summary>查看最近一次工具调用</summary><pre>{JSON.stringify(latest.tool_calls, null, 2)}</pre></details>}
      <form onSubmit={submit}><input value={input} onChange={(event) => setInput(event.target.value)} placeholder="例如：订单1001现在到哪里了？" /><button disabled={loading}>发送</button></form>
    </section>
  </main>;
}
