// Conversations, kept in this browser's localStorage and shared with React
// through useSyncExternalStore.

import { useSyncExternalStore } from "react";
import type { AnswerStats } from "./ask";

export type MessageStatus = "streaming" | "done" | "stopped" | "error";

export type Message = {
  id: string;
  role: "user" | "assistant";
  content: string;
  status?: MessageStatus;
  error?: string;
  stats?: AnswerStats;
};

export type Conversation = {
  id: string;
  title: string;
  messages: Message[];
  updatedAt: number;
};

const STORAGE_KEY = "chat.conversations.v1";
const EMPTY: Conversation[] = [];

let state: Conversation[] | null = null;
let saveTimer: ReturnType<typeof setTimeout> | undefined;
const listeners = new Set<() => void>();

function load(): Conversation[] {
  try {
    const saved = JSON.parse(localStorage.getItem(STORAGE_KEY) ?? "[]") as Conversation[];
    // A reply that was streaming when the page closed can't resume.
    return saved.map((c) => ({
      ...c,
      messages: c.messages.map((m) => (m.status === "streaming" ? { ...m, status: "stopped" } : m)),
    }));
  } catch {
    return [];
  }
}

function getSnapshot(): Conversation[] {
  if (state === null) state = load();
  return state;
}

function subscribe(listener: () => void) {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

function setState(next: Conversation[]) {
  state = next;
  listeners.forEach((l) => l());
  // Streaming updates arrive many times a second; save at most every 300ms.
  clearTimeout(saveTimer);
  saveTimer = setTimeout(() => {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(state));
    } catch {
      // Storage full or blocked: the chat still works for this session.
    }
  }, 300);
}

export function useConversations(): Conversation[] {
  return useSyncExternalStore(subscribe, getSnapshot, () => EMPTY);
}

/** The current state of one conversation, outside React's render cycle. */
export function getConversation(id: string | null): Conversation | undefined {
  return id === null ? undefined : getSnapshot().find((c) => c.id === id);
}

export function newId(): string {
  return crypto.randomUUID();
}

export function createConversation(firstQuestion: string): string {
  const id = newId();
  const title = firstQuestion.replace(/\s+/g, " ").trim().slice(0, 60);
  setState([{ id, title, messages: [], updatedAt: Date.now() }, ...getSnapshot()]);
  return id;
}

export function updateConversation(id: string, update: (c: Conversation) => Conversation) {
  setState(getSnapshot().map((c) => (c.id === id ? { ...update(c), updatedAt: Date.now() } : c)));
}

export function updateMessage(conversationId: string, messageId: string, update: (m: Message) => Message) {
  updateConversation(conversationId, (c) => ({
    ...c,
    messages: c.messages.map((m) => (m.id === messageId ? update(m) : m)),
  }));
}

export function deleteConversation(id: string) {
  setState(getSnapshot().filter((c) => c.id !== id));
}
