"use client";

import { useEffect, useRef, useState } from "react";
import { API_URL, ask, fitHistory, type Turn } from "@/lib/ask";
import {
  createConversation,
  deleteConversation,
  getConversation,
  newId,
  updateConversation,
  updateMessage,
  useConversations,
  type Message,
} from "@/lib/conversations";
import Composer from "./Composer";
import MessageView from "./MessageView";
import Sidebar from "./Sidebar";
import { SidebarIcon, SparkIcon } from "./icons";

/** Completed exchanges to send as context. Exchanges with no reply are left out. */
function historyFrom(messages: Message[]): Turn[] {
  const turns: Turn[] = [];
  for (let i = 0; i + 1 < messages.length; i += 2) {
    const [question, answer] = [messages[i], messages[i + 1]];
    if (answer.content.trim()) {
      turns.push({ role: "user", content: question.content }, { role: "assistant", content: answer.content });
    }
  }
  return fitHistory(turns);
}

export default function Chat() {
  const conversations = useConversations();
  const [activeId, setActiveId] = useState<string | null>(null);
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [streaming, setStreaming] = useState(false);
  const abortRef = useRef<AbortController | null>(null);
  const scrollRef = useRef<HTMLDivElement>(null);
  const stickToBottom = useRef(true);

  const active = conversations.find((c) => c.id === activeId) ?? null;
  const activeMessages = active?.messages;
  const messages = activeMessages ?? [];

  // Follow the streaming answer unless the reader has scrolled up.
  useEffect(() => {
    const el = scrollRef.current;
    if (el && stickToBottom.current) el.scrollTop = el.scrollHeight;
  }, [activeMessages]);

  async function send(question: string, conversationId = activeId) {
    const history = historyFrom(getConversation(conversationId)?.messages ?? []);
    const id = conversationId ?? createConversation(question);
    setActiveId(id);

    const answerId = newId();
    updateConversation(id, (c) => ({
      ...c,
      messages: [
        ...c.messages,
        { id: newId(), role: "user", content: question },
        { id: answerId, role: "assistant", content: "", status: "streaming" },
      ],
    }));
    const patch = (update: (m: Message) => Message) => updateMessage(id, answerId, update);

    const controller = new AbortController();
    abortRef.current = controller;
    stickToBottom.current = true;
    setStreaming(true);
    try {
      let finished = false;
      for await (const event of ask(question, history, controller.signal)) {
        if (event.type === "text") {
          patch((m) => ({ ...m, content: m.content + event.text }));
        } else if (event.type === "done") {
          const { model, tokens_used, usage, latency_ms, cost_usd } = event;
          patch((m) => ({ ...m, status: "done", stats: { model, tokens_used, usage, latency_ms, cost_usd } }));
          finished = true;
        } else if (event.type === "error") {
          patch((m) => ({ ...m, status: "error", error: event.message }));
          finished = true;
        }
      }
      if (!finished) {
        patch((m) => ({ ...m, status: "error", error: "The connection to the server was lost." }));
      }
    } catch {
      if (controller.signal.aborted) {
        patch((m) => ({ ...m, status: "stopped" }));
      } else {
        patch((m) => ({
          ...m,
          status: "error",
          error: `Could not reach the server at ${API_URL}. Is the backend running?`,
        }));
      }
    } finally {
      abortRef.current = null;
      setStreaming(false);
    }
  }

  function retry() {
    if (!active || messages.length < 2 || streaming) return;
    const question = messages[messages.length - 2].content;
    updateConversation(active.id, (c) => ({ ...c, messages: c.messages.slice(0, -2) }));
    send(question, active.id);
  }

  function newChat() {
    abortRef.current?.abort();
    setActiveId(null);
    setSidebarOpen(false);
  }

  const empty = messages.length === 0;

  return (
    <div className="app">
      <Sidebar
        open={sidebarOpen}
        conversations={conversations}
        activeId={activeId}
        onToggle={() => setSidebarOpen((o) => !o)}
        onNewChat={newChat}
        onSelect={(id) => {
          abortRef.current?.abort();
          setActiveId(id);
          setSidebarOpen(false);
        }}
        onDelete={(id) => {
          if (id === activeId) newChat();
          deleteConversation(id);
        }}
      />

      <main className="main">
        <header className="topbar">
          <button
            type="button"
            className="icon-button sidebar-toggle"
            onClick={() => setSidebarOpen(true)}
            aria-label="Open sidebar"
          >
            <SidebarIcon />
          </button>
          <h1 className="topbar-title">{active?.title ?? ""}</h1>
        </header>

        {empty ? (
          <div className="welcome">
            <h2 className="greeting">
              <SparkIcon size={36} />
              <span>How can I help you today?</span>
            </h2>
            <Composer
              placeholder="How can I help you today?"
              streaming={streaming}
              onSend={(q) => send(q)}
              onStop={() => abortRef.current?.abort()}
            />
          </div>
        ) : (
          <>
            <div
              className="thread"
              ref={scrollRef}
              onScroll={(e) => {
                const el = e.currentTarget;
                stickToBottom.current = el.scrollHeight - el.scrollTop - el.clientHeight < 80;
              }}
            >
              <div className="thread-inner">
                {messages.map((m, i) => (
                  <MessageView
                    key={m.id}
                    message={m}
                    isLast={i === messages.length - 1}
                    onRetry={streaming ? undefined : retry}
                  />
                ))}
              </div>
            </div>
            <div className="dock">
              <Composer
                placeholder="Reply…"
                streaming={streaming}
                onSend={(q) => send(q)}
                onStop={() => abortRef.current?.abort()}
              />
              <p className="disclaimer">Claude can make mistakes. Please double-check responses.</p>
            </div>
          </>
        )}
      </main>
    </div>
  );
}
