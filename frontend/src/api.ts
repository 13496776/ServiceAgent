export type ChatResponse = {
  session_id: string; reply: string; intent: string; agent: string; trace: string[];
  tool_calls: Array<{ name: string; result: unknown }>; status: string;
  termination_reason: string; rounds: number; requires_confirmation: boolean;
};

// Demo only. Production should obtain a short-lived bearer token from its own identity provider.
const apiKey = import.meta.env.VITE_CUSTOMER_SERVICE_API_KEY ?? "demo-customer-token";

const request = async <T>(path: string, options?: RequestInit): Promise<T> => {
  const response = await fetch(`/api${path}`, { headers: { "Content-Type": "application/json", "Authorization": `Bearer ${apiKey}`, ...(options?.headers ?? {}) }, ...options });
  if (!response.ok) throw new Error((await response.json().catch(() => null))?.detail ?? `请求失败：${response.status}`);
  return response.json() as Promise<T>;
};

export const api = {
  chat: (session_id: string, message: string) => request<ChatResponse>("/chat", { method: "POST", body: JSON.stringify({ session_id, message }) }),
  status: () => request<{ retrieval: Record<string, string>; memory: string }>("/rag/status"),
  evaluation: () => request<{ metrics: Record<string, number>; case_count: number }>("/eval/retrieval"),
};
