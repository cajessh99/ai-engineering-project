"use client";

import type { Conversation } from "@/lib/conversations";
import { PlusIcon, SidebarIcon, TrashIcon } from "./icons";

type Props = {
  open: boolean;
  conversations: Conversation[];
  activeId: string | null;
  onToggle: () => void;
  onNewChat: () => void;
  onSelect: (id: string) => void;
  onDelete: (id: string) => void;
};

export default function Sidebar({ open, conversations, activeId, onToggle, onNewChat, onSelect, onDelete }: Props) {
  return (
    <>
      <aside className={`sidebar${open ? " open" : ""}`} aria-label="Conversations">
        <div className="sidebar-top">
          <button type="button" className="icon-button" onClick={onToggle} aria-label="Close sidebar">
            <SidebarIcon />
          </button>
          <span className="wordmark">Chat</span>
        </div>

        <button type="button" className="new-chat" onClick={onNewChat}>
          <span className="new-chat-icon">
            <PlusIcon size={16} />
          </span>
          New chat
        </button>

        {conversations.length > 0 && <h2 className="sidebar-heading">Recents</h2>}
        <ul className="recents">
          {conversations.map((c) => (
            <li key={c.id} className={c.id === activeId ? "active" : undefined}>
              <button type="button" className="recent" onClick={() => onSelect(c.id)} title={c.title}>
                {c.title || "Untitled"}
              </button>
              <button
                type="button"
                className="icon-button delete"
                onClick={() => onDelete(c.id)}
                aria-label={`Delete “${c.title}”`}
              >
                <TrashIcon size={15} />
              </button>
            </li>
          ))}
        </ul>
      </aside>
      {open && <div className="scrim" onClick={onToggle} aria-hidden="true" />}
    </>
  );
}
