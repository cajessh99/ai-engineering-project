"use client";

import { useLayoutEffect, useRef, useState } from "react";
import { MAX_QUESTION_CHARS } from "@/lib/ask";
import { ArrowUpIcon, StopIcon } from "./icons";

type Props = {
  placeholder: string;
  streaming: boolean;
  onSend: (text: string) => void;
  onStop: () => void;
};

export default function Composer({ placeholder, streaming, onSend, onStop }: Props) {
  const [text, setText] = useState("");
  const ref = useRef<HTMLTextAreaElement>(null);
  const canSend = text.trim().length > 0 && !streaming;

  // Grow with the text, up to the CSS max-height.
  useLayoutEffect(() => {
    const el = ref.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${el.scrollHeight}px`;
  }, [text]);

  function submit() {
    if (!canSend) return;
    onSend(text.trim());
    setText("");
  }

  return (
    <form
      className="composer"
      onSubmit={(e) => {
        e.preventDefault();
        submit();
      }}
      onClick={() => ref.current?.focus()}
    >
      <textarea
        ref={ref}
        rows={1}
        autoFocus
        value={text}
        maxLength={MAX_QUESTION_CHARS}
        placeholder={placeholder}
        aria-label="Message"
        onChange={(e) => setText(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
            e.preventDefault();
            submit();
          }
        }}
      />
      <div className="composer-row">
        <span className="composer-hint">
          {text.length > MAX_QUESTION_CHARS * 0.9
            ? `${text.length} / ${MAX_QUESTION_CHARS}`
            : "Sonnet 5.5"}
        </span>
        {streaming ? (
          <button type="button" className="send-button" onClick={onStop} aria-label="Stop response">
            <StopIcon />
          </button>
        ) : (
          <button type="submit" className="send-button" disabled={!canSend} aria-label="Send message">
            <ArrowUpIcon size={18} />
          </button>
        )}
      </div>
    </form>
  );
}
