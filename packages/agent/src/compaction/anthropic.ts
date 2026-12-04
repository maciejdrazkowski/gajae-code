/**
 * Anthropic on-demand compaction (`compaction: {type: "summarize"}`, beta
 * `compact-2026-09-04`).
 *
 * The request carries the conversation as the model saw it: the same message
 * conversion as a normal turn (signed thinking blocks unchanged), the live
 * system prompt, and the live tools. The API summarizes it server-side, earlier
 * thinking included, and returns one `compaction` block whose readable text
 * becomes the compaction summary. The signed block is kept next to the summary
 * text in `preserveData` and replayed unchanged, as the first message, on later
 * requests to the same provider.
 */
import {
	ANTHROPIC_COMPACTION_INSTRUCTIONS_MAX_CHARS,
	type AnthropicCompactionBlockPayload,
	type AssistantMessage,
	type Context,
	isAnthropicThinkingSignatureInvalidError,
	type Model,
	type SimpleStreamOptions,
	supportsAnthropicOnDemandCompaction,
} from "@gajae-code/ai";
import { type AgentTelemetry, instrumentedCompleteSimple } from "../telemetry";

export const ANTHROPIC_COMPACTION_BLOCK_PRESERVE_KEY = "anthropicCompactionBlock";

/**
 * The block as stored with the compaction entry. `summary` is the entry's summary text when the block
 * was written (the block's text plus the file-operation tags), so a later edit of the text is
 * detected and the text wins. A record also marks the compaction as summarizing the whole
 * conversation: no recent messages are kept after it.
 */
export type AnthropicCompactionBlockPreserveData = AnthropicCompactionBlockPayload & { summary: string };

function parsePreservedBlock(value: unknown): AnthropicCompactionBlockPreserveData | undefined {
	if (!value || typeof value !== "object") return undefined;
	const record = value as Record<string, unknown>;
	if (record.type !== "anthropicCompactionBlock") return undefined;
	const { provider, model, content, signature, summary } = record;
	if (typeof provider !== "string" || provider.length === 0) return undefined;
	if (typeof model !== "string" || model.length === 0) return undefined;
	if (typeof content !== "string" || content.length === 0) return undefined;
	if (typeof signature !== "string" || signature.length === 0) return undefined;
	if (typeof summary !== "string") return undefined;
	return { type: "anthropicCompactionBlock", provider, model, content, signature, summary };
}

/** True when the compaction summarized the whole conversation, so the session context keeps no recent messages after it. */
export function anthropicCompactionBlockCoversKeptMessages(preserveData: Record<string, unknown> | undefined): boolean {
	return parsePreservedBlock(preserveData?.[ANTHROPIC_COMPACTION_BLOCK_PRESERVE_KEY]) !== undefined;
}

/** The block to replay for a compaction entry, only while the entry still carries the summary text it was stored with. */
export function getPreservedAnthropicCompactionBlock(
	preserveData: Record<string, unknown> | undefined,
	summary: string,
): AnthropicCompactionBlockPayload | undefined {
	const stored = parsePreservedBlock(preserveData?.[ANTHROPIC_COMPACTION_BLOCK_PRESERVE_KEY]);
	if (!stored || stored.summary !== summary) return undefined;
	return {
		type: "anthropicCompactionBlock",
		provider: stored.provider,
		model: stored.model,
		content: stored.content,
		signature: stored.signature,
	};
}

export function withAnthropicCompactionBlockPreserveData(
	preserveData: Record<string, unknown> | undefined,
	block: AnthropicCompactionBlockPreserveData | undefined,
): Record<string, unknown> | undefined {
	if (block) return { ...(preserveData ?? {}), [ANTHROPIC_COMPACTION_BLOCK_PRESERVE_KEY]: block };
	if (!preserveData || !(ANTHROPIC_COMPACTION_BLOCK_PRESERVE_KEY in preserveData)) return preserveData;
	const { [ANTHROPIC_COMPACTION_BLOCK_PRESERVE_KEY]: _removed, ...rest } = preserveData;
	return Object.keys(rest).length > 0 ? rest : undefined;
}

/** What a native compaction request returned: the summary text and, when the API signed one, the block. */
export interface AnthropicNativeCompactionResult {
	summary: string;
	block?: AnthropicCompactionBlockPayload;
}

/** First-party Anthropic Messages models documented to support on-demand compaction. */
export function shouldUseAnthropicNativeCompaction(model: Model): boolean {
	return (
		model.api === "anthropic-messages" &&
		model.provider === "anthropic" &&
		supportsAnthropicOnDemandCompaction(model.id)
	);
}

/**
 * True when the provider reported the documented 400: a replayed thinking
 * signature failed the prefix check. The provider deliberately does not repair
 * this for a compaction request, so the reason is named for the health hook.
 */
function rejectedThinkingSignature(status: number | undefined, detail: string | undefined): boolean {
	if (!detail) return false;
	const error = Object.assign(new Error(detail), status === undefined ? {} : { status });
	return isAnthropicThinkingSignatureInvalidError(error);
}

const REJECTED_THINKING_SIGNATURE_REASON =
	"Anthropic rejected the compaction request: thinking signature rejected (HTTP 400); the local summary runs without thinking";

/**
 * Request a server-side summary of `context`. Resolves to the summary text and
 * the signed block that carried it, or
 * throws with the reason when no usable summary came back (refusal, a plain
 * stop without compaction proof, empty text, max_tokens, tool_use, or an HTTP
 * error), so the caller can fall back to local summarization.
 */
export async function requestAnthropicNativeCompaction(
	model: Model,
	context: Context,
	instructions: string,
	options: SimpleStreamOptions,
	telemetry?: AgentTelemetry,
): Promise<AnthropicNativeCompactionResult> {
	if (instructions.trim().length === 0 || instructions.length > ANTHROPIC_COMPACTION_INSTRUCTIONS_MAX_CHARS) {
		throw new Error(
			`Anthropic native compaction instructions are ${instructions.length} characters (allowed 1-${ANTHROPIC_COMPACTION_INSTRUCTIONS_MAX_CHARS})`,
		);
	}
	let response: AssistantMessage;
	try {
		response = await instrumentedCompleteSimple(
			model,
			context,
			{ ...options, anthropicCompaction: { type: "summarize", instructions } },
			{ telemetry, oneshotKind: "compaction_native" },
		);
	} catch (err) {
		if (isAnthropicThinkingSignatureInvalidError(err)) {
			throw new Error(`${REJECTED_THINKING_SIGNATURE_REASON}: ${err instanceof Error ? err.message : String(err)}`);
		}
		throw err;
	}
	if (response.stopReason !== "stop") {
		if (response.stopReason === "error" && rejectedThinkingSignature(response.errorStatus, response.errorMessage)) {
			throw new Error(`${REJECTED_THINKING_SIGNATURE_REASON}: ${response.errorMessage}`);
		}
		const detail = response.errorMessage ? `: ${response.errorMessage}` : "";
		throw new Error(`Anthropic native compaction stopped with ${response.stopReason}${detail}`);
	}
	// `mapStopReason` maps both `end_turn` and `compaction` to `stop`, so a
	// plain `stop` alone proves nothing: a proxy that ignored the beta or the
	// compaction field answers the last user turn, and that answer must reach
	// the fallback below, not replace the discarded history as a "summary".
	if (!response.compaction) {
		throw new Error(
			"Anthropic native compaction reply carries no proof of compaction (stop reason was not compaction and no compaction block streamed)",
		);
	}
	const summary = response.content
		.filter((block): block is { type: "text"; text: string } => block.type === "text")
		.map(block => block.text)
		.join("\n")
		.trim();
	if (!summary) {
		throw new Error("Anthropic native compaction returned no summary text");
	}
	const payload = response.providerPayload;
	const block =
		payload?.type === "anthropicCompactionBlock" && payload.content.trim() === summary ? payload : undefined;
	return { summary, block };
}
