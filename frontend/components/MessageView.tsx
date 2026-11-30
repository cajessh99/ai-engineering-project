"use client";

import { memo, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkBreaks from "remark-breaks";
import remarkGfm from "remark-gfm";
import type { AnswerStats } from "@/lib/ask";
import type { Message } from "@/lib/conversations";
import { CheckIcon, CopyIcon, RetryIcon, SparkIcon } from "./icons";

const Markdown = memo(function Markdown({ text }: { text: string }) {
  return (
    <ReactMarkdown
      // remark-breaks keeps single line breaks (poems, one-item-per-line lists).
      remarkPlugins={[remarkGfm, remarkBreaks]}
      components={{
        a: ({ href, children }) => (
          <a href={href} target="_blank" rel="noreferrer noopener">
            {children}
          </a>
        ),
      }}
    >
      {text}
    </ReactMarkdown>
  );
});

function CopyButton({ text }: { text: string }) {
  const [copied, setCopied] = useState(false);
  return (
    <button
      type="button"
      className="icon-button"
      aria-label={copied ? "Copied" : "Copy response"}
      title={copied ? "Copied" : "Copy"}
      onClick={async () => {
        try {
          await navigator.clipboard.writeText(text);
          setCopied(true);
          setTimeout(() => setCopied(false), 1500);
        } catch {
          // Clipboard blocked; nothing useful to do.
        }
      }}
    >
      {copied ? <CheckIcon size={16} /> : <CopyIcon size={16} />}
    </button>
  );
}

const count = new Intl.NumberFormat("en-US");

function formatCost(usd: number | null): string | null {
  if (usd === null) return null;
  return usd < 0.01 ? `<$0.01` : `$${usd.toFixed(usd < 1 ? 3 : 2)}`;
}

/** Tokens, cost and time for a finished answer; the full breakdown is in the tooltip. */
function Stats({ stats }: { stats: AnswerStats }) {
  const { usage } = stats;
  // Answers saved before tokens_used existed only have the breakdown.
  const tokens =
    stats.tokens_used ??
    usage.input_tokens + usage.cache_creation_input_tokens + usage.cache_read_input_tokens + usage.output_tokens;
  const cost = formatCost(stats.cost_usd);
  const seconds = (stats.latency_ms / 1000).toFixed(1);
  const detail = [
    stats.model,
    `${count.format(usage.input_tokens)} input tokens`,
    usage.cache_read_input_tokens ? `${count.format(usage.cache_read_input_tokens)} cached input tokens` : null,
    usage.cache_creation_input_tokens ? `${count.format(usage.cache_creation_input_tokens)} cache-write tokens` : null,
    `${count.format(usage.output_tokens)} output tokens`,
    stats.cost_usd === null ? "Cost unknown for this model" : `Estimated cost $${stats.cost_usd.toFixed(4)}`,
  ]
    .filter(Boolean)
    .join("\n");

  return (
    <span className="stats" title={detail}>
      {[`${count.format(tokens)} tokens`, cost, `${seconds}s`].filter(Boolean).join(" · ")}
    </span>
  );
}

type Props = { message: Message; isLast: boolean; onRetry?: () => void };

export default function MessageView({ message, isLast, onRetry }: Props) {
  if (message.role === "user") {
    return (
      <div className="message user">
        <div className="user-bubble">{message.content}</div>
      </div>
    );
  }

  const streaming = message.status === "streaming";
  const waiting = streaming && !message.content;

  return (
    <div className="message assistant" aria-busy={streaming}>
      {waiting ? (
        <div className="thinking" role="status">
          <SparkIcon size={22} />
          <span>Thinking…</span>
        </div>
      ) : (
        <div className="prose">
          <Markdown text={message.content} />
          {streaming && <span className="cursor" aria-hidden="true" />}
        </div>
      )}

      {message.status === "error" && <p className="notice error">{message.error}</p>}
      {message.status === "stopped" && <p className="notice">Response stopped.</p>}

      {!streaming && (
        <div className="message-actions">
          {isLast && <SparkIcon size={20} />}
          {message.content && <CopyButton text={message.content} />}
          {isLast && onRetry && message.status !== "done" && (
            <button type="button" className="icon-button" onClick={onRetry} aria-label="Retry" title="Retry">
              <RetryIcon size={16} />
            </button>
          )}
          {message.stats && <Stats stats={message.stats} />}
        </div>
      )}
    </div>
  );
}
