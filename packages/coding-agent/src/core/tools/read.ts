import type { ImageContent, ModelImageResizeOptions, TextContent } from "@earendil-works/pi-ai";
import { constants } from "fs";
import { access as fsAccess, open as fsOpen, readFile as fsReadFile } from "fs/promises";
import { type Static, Type } from "typebox";
import { TextDecoder } from "util";
import { processImage } from "../../utils/image-process.ts";
import { detectSupportedImageMimeTypeFromFile } from "../../utils/mime.ts";
import type { ExtensionContext, ToolDefinition } from "../extensions/types.ts";
import { resolveReadPathAsync } from "./path-utils.ts";
import { readRenderers } from "./renderers/read.ts";
import { type TypeBoxAgentTool, wrapToolDefinition } from "./tool-definition-wrapper.ts";
import {
	DEFAULT_MAX_BYTES,
	DEFAULT_MAX_LINES,
	formatSize,
	STRUCTURED_OUTPUT_MAX_BYTES,
	type TruncationResult,
	truncateHead,
} from "./truncate.ts";

const readSchema = Type.Object({
	path: Type.String({ description: "Path to the file to read (relative or absolute)" }),
	offset: Type.Optional(Type.Number({ description: "Line number to start reading from (1-indexed)" })),
	limit: Type.Optional(Type.Number({ description: "Maximum number of lines to read" })),
});

export const readToolSystemPromptContribution = {
	snippet: "Read file contents",
	guidelines: ["Use read to examine files instead of cat or sed."],
} as const;

export type ReadToolInput = Static<typeof readSchema>;

/**
 * Result for programmatic callers such as codemode scripts: the text for text files, without the model's
 * line limit and notices and up to STRUCTURED_OUTPUT_MAX_BYTES (#11699), and an image block for images
 * that codemode's `image()` accepts. `note` is the text that goes with the image, such as resize hints.
 * Property descriptions are left out so the type stays on one line in tool descriptions.
 */
const readOutputSchema = Type.Union([
	Type.String(),
	Type.Object({ type: Type.Literal("image"), data: Type.String(), mimeType: Type.String(), note: Type.String() }),
]);

export type ReadToolOutput = Static<typeof readOutputSchema>;

export interface ReadToolDetails {
	truncation?: TruncationResult;
	/**
	 * Id of the model that was selected when the image was read, if it has no image input. Shown to the user only:
	 * the model gets pi-ai's placeholder per request, so the stored result stays right after a model switch.
	 */
	imageUnsupportedByModel?: string;
}

/**
 * Pluggable operations for the read tool.
 * Override these to delegate file reading to remote systems (for example SSH).
 */
export interface ReadOperations {
	/** Read file contents as a Buffer */
	readFile: (absolutePath: string) => Promise<Buffer>;
	/** Check if file is readable (throw if not) */
	access: (absolutePath: string) => Promise<void>;
	/** Detect image MIME type, return null or undefined for non-images */
	detectImageMimeType?: (absolutePath: string) => Promise<string | null | undefined>;
	/**
	 * Stream file contents in chunks. When present, text files are read through it and only the lines
	 * that will be shown are kept in memory; otherwise readFile loads the whole file. Stop reading when
	 * the signal aborts; the read tool also stops consuming the stream then.
	 */
	createReadStream?: (absolutePath: string, options: { signal?: AbortSignal }) => AsyncIterable<Uint8Array>;
}

const defaultReadOperations: ReadOperations = {
	readFile: (path) => fsReadFile(path),
	createReadStream: readLocalFileChunks,
	access: (path) => fsAccess(path, constants.R_OK),
	detectImageMimeType: detectSupportedImageMimeTypeFromFile,
};

/**
 * Stream a local file the way fs.readFile reads it: a regular file up to its size when opened, so text
 * appended during the read is not counted and a growing file still ends; a file reporting size 0 (such
 * as /proc files) and other file types until EOF. Abort is left to the read tool, which stops consuming
 * the stream when its signal aborts; leaving its loop closes the stream.
 */
async function* readLocalFileChunks(path: string): AsyncIterable<Uint8Array> {
	const handle = await fsOpen(path, "r");
	try {
		const stats = await handle.stat();
		const end = stats.isFile() && stats.size > 0 ? stats.size - 1 : undefined;
		// No signal for the stream: one that aborts before the stream's iterator attaches makes the stream
		// emit an 'error' no listener handles, which crashes the process (#11956).
		yield* handle.createReadStream({ end, autoClose: false });
	} finally {
		await handle.close();
	}
}

export interface ReadToolOptions {
	/** Whether to auto-resize images. Default: true */
	autoResizeImages?: boolean;
	/** Fallback resize profile when the execution context has no model metadata. */
	resizeOptions?: ModelImageResizeOptions;
	/** Custom operations for file reading. Default: local filesystem */
	operations?: ReadOperations;
}

/** The image block and its note, or the note for images that could not be processed. */
function toReadOutput(content: (TextContent | ImageContent)[]): ReadToolOutput {
	const text = content.find((block) => block.type === "text")?.text ?? "";
	const image = content.find((block) => block.type === "image");
	return image ? { type: "image", data: image.data, mimeType: image.mimeType, note: text } : text;
}

/** The lines a read shows, with the file's line count; line counts follow `text.split("\n")`. */
interface SelectedLines {
	totalFileLines: number;
	truncation: TruncationResult;
	/** The selected lines for scripts: whole lines up to STRUCTURED_OUTPUT_MAX_BYTES, with no line limit. */
	scriptText: string;
	/** Bytes of the first selected line, for the notice when it alone exceeds the byte limit. */
	firstLineBytes: number;
}

/**
 * Whether a range can be streamed. Other values (fractional, negative limit) keep the whole-file path,
 * whose array slicing defines what they select, for example limit -1 as all lines but the last.
 */
function isStreamableRange(offset: number | undefined, limit: number | undefined): boolean {
	return (
		(offset === undefined || Number.isInteger(offset)) &&
		(limit === undefined || (Number.isInteger(limit) && limit >= 0))
	);
}

const SCRIPT_TRUNCATION = { maxLines: Number.MAX_SAFE_INTEGER, maxBytes: STRUCTURED_OUTPUT_MAX_BYTES };

/** Select lines from a whole file in memory: for operations without createReadStream and unusual ranges. */
function selectLinesFromBuffer(buffer: Buffer, startLine: number, limit: number | undefined): SelectedLines {
	const allLines = buffer.toString("utf-8").split("\n");
	const endLine = limit === undefined ? undefined : Math.min(startLine + limit, allLines.length);
	const selected = allLines.slice(startLine, endLine).join("\n");
	const truncation = truncateHead(selected);
	const scriptText = truncateHead(selected, SCRIPT_TRUNCATION).content;
	const firstLineBytes = truncation.firstLineExceedsLimit ? Buffer.byteLength(allLines[startLine], "utf-8") : 0;
	return { totalFileLines: allLines.length, truncation, scriptText, firstLineBytes };
}

const STORED_BATCH_LINES = 1024;

/**
 * Select lines from a file read in chunks. Only lines the script text can hold are stored, which covers
 * the model's smaller caps; the rest are counted, so memory does not grow with the file. Stops reading
 * when the signal aborts.
 */
async function selectLinesFromStream(
	chunks: AsyncIterable<Uint8Array>,
	startLine: number,
	limit: number | undefined,
	signal: AbortSignal | undefined,
): Promise<SelectedLines> {
	const endLine = limit === undefined ? Number.POSITIVE_INFINITY : startLine + limit;
	// Non-fatal UTF-8 that keeps a byte order mark decodes like Buffer.toString("utf-8").
	const decoder = new TextDecoder("utf-8", { ignoreBOM: true });
	// Stored lines, joined into one string per STORED_BATCH_LINES lines (#11699). The 1MB script text can
	// hold about a million empty lines, and a string per line costs far more than its text: kept one per
	// line, they more than doubled the heap a read of 4 million empty lines needs. 1024 lines per batch
	// make at most about a thousand batches, and the array of the batch being filled stays small.
	const storedBatches: string[] = [];
	let batch: string[] = [];
	let storedLineCount = 0;
	// Size of the stored lines joined by "\n", in UTF-8 bytes and in UTF-16 code units (string length).
	let storedBytes = 0;
	let storedLength = 0;
	// End of the lines the model's truncateHead gets, once storing is past the model's caps: the lines
	// storing kept before scripts got more, so the model output does not change and truncateHead splits
	// about 2000 lines, not a million.
	let modelEnd: number | undefined;
	// End of the script text, which matches truncateHead(stored, SCRIPT_TRUNCATION).content without
	// splitting the stored text into lines. truncateHead keeps whole lines while their size, with a "\n"
	// before each but the first, fits the cap, and stops at the first that does not; storedBytes is that
	// running size, so scriptEnd stops at the same line. Cases that follow:
	// - Stored text within the cap: truncateHead returns it unchanged, and every line fits.
	// - A first line over the cap: truncateHead returns "", and scriptEnd stays 0.
	// - A trailing empty line truncateHead drops from text over the cap: it costs the byte past the cap,
	//   so it is left out here too.
	let scriptEnd = 0;
	let storedPastCaps = false;
	let line = 0;
	let selectedLines = 0;
	let selectedBytes = 0;
	let firstLineBytes = 0;
	let lastLineEmpty = true;
	// The selected line being read: its text, while it is stored, and its size.
	let pieces: string[] | undefined = [];
	let lineBytes = 0;
	let lineHasText = false;

	const appendToLine = (text: string, start: number, end: number) => {
		lineHasText = true;
		if (!pieces) return;
		const piece = text.slice(start, end);
		// A line over the script cap is never shown, and a first line over it is only measured: never store
		// all of a 1 GB line.
		if (lineBytes <= STRUCTURED_OUTPUT_MAX_BYTES) pieces.push(piece);
		lineBytes += Buffer.byteLength(piece, "utf-8");
	};
	const finishLine = () => {
		if (pieces) {
			if (selectedLines === 0) firstLineBytes = lineBytes;
			// Storing stops after the first line past the script cap: scriptEnd needs no later line, and the
			// model's caps are smaller.
			if (storedBytes > STRUCTURED_OUTPUT_MAX_BYTES) storedPastCaps = true;
			// The model's lines end with the first line past its caps: truncateHead ignores a trailing empty
			// line, so the line after the cap must be there for it to decide truncation as for the full text.
			const pastModelCaps = storedLineCount > DEFAULT_MAX_LINES || storedBytes > DEFAULT_MAX_BYTES;
			const text = pieces.join("");
			const separator = storedLineCount > 0 ? 1 : 0;
			storedBytes += Buffer.byteLength(text, "utf-8") + separator;
			storedLength += text.length + separator;
			if (pastModelCaps && modelEnd === undefined) modelEnd = storedLength;
			if (storedBytes <= STRUCTURED_OUTPUT_MAX_BYTES) scriptEnd = storedLength;
			batch.push(text);
			storedLineCount++;
			if (batch.length === STORED_BATCH_LINES) {
				storedBatches.push(batch.join("\n"));
				batch = [];
			}
		}
		selectedLines++;
		lastLineEmpty = !lineHasText;
		pieces = storedPastCaps ? undefined : [];
		lineBytes = 0;
		lineHasText = false;
	};
	const select = (text: string) => {
		let position = 0;
		// Start of the selected text in this piece, measured as a whole: the joined lines' size.
		let selectionStart = -1;
		while (true) {
			const selected = line >= startLine && line < endLine;
			if (selected && selectionStart === -1) selectionStart = position;
			const newline = text.indexOf("\n", position);
			const end = newline === -1 ? text.length : newline;
			if (selected && end > position) appendToLine(text, position, end);
			if (newline === -1) break;
			if (selected) {
				finishLine();
				if (line + 1 === endLine) {
					selectedBytes += Buffer.byteLength(text.slice(selectionStart, newline), "utf-8");
					selectionStart = -1;
				}
			}
			line++;
			position = newline + 1;
		}
		if (selectionStart !== -1) selectedBytes += Buffer.byteLength(text.slice(selectionStart), "utf-8");
	};

	for await (const chunk of chunks) {
		// Leaving the loop closes the stream.
		if (signal?.aborted) throw new Error("Operation aborted");
		select(decoder.decode(chunk, { stream: true }));
	}
	select(decoder.decode());
	if (line >= startLine && line < endLine) finishLine();
	if (batch.length > 0) storedBatches.push(batch.join("\n"));
	const stored = storedBatches.join("\n");
	const truncation: TruncationResult = {
		...truncateHead(modelEnd === undefined ? stored : stored.slice(0, modelEnd)),
		// truncateHead's counts for the joined selected lines, which drop a trailing empty line.
		totalLines: selectedBytes === 0 ? 0 : selectedLines - (lastLineEmpty ? 1 : 0),
		totalBytes: selectedBytes,
	};
	const scriptText = stored.slice(0, scriptEnd);
	return { totalFileLines: line + 1, truncation, scriptText, firstLineBytes };
}

export function createReadToolDefinition(
	cwd: string,
	options?: ReadToolOptions,
): ToolDefinition<typeof readSchema, ReadToolDetails | undefined> {
	const autoResizeImages = options?.autoResizeImages ?? true;
	const fallbackResizeOptions = options?.resizeOptions;
	const ops = options?.operations ?? defaultReadOperations;
	return {
		name: "read",
		label: "read",
		description: `Read the contents of a file. Supports text files and images (jpg, png, gif, webp, bmp). Images are sent as attachments. For text files, output is truncated to ${DEFAULT_MAX_LINES} lines or ${DEFAULT_MAX_BYTES / 1024}KB (whichever is hit first). Use offset/limit for large files. When you need the full file, continue with offset until complete.`,
		promptSnippet: readToolSystemPromptContribution.snippet,
		promptGuidelines: [...readToolSystemPromptContribution.guidelines],
		parameters: readSchema,
		outputSchema: readOutputSchema,
		constrainedSampling: { type: "json_schema", strict: "prefer" },
		async execute(
			_toolCallId,
			{ path, offset, limit }: { path: string; offset?: number; limit?: number },
			signal?: AbortSignal,
			_onUpdate?,
			ctx?: ExtensionContext,
		) {
			return new Promise<{
				content: (TextContent | ImageContent)[];
				details: ReadToolDetails | undefined;
				structuredContent: ReadToolOutput;
			}>((resolve, reject) => {
				if (signal?.aborted) {
					reject(new Error("Operation aborted"));
					return;
				}
				let aborted = false;
				const onAbort = () => {
					aborted = true;
					reject(new Error("Operation aborted"));
				};
				signal?.addEventListener("abort", onAbort, { once: true });

				(async () => {
					try {
						const absolutePath = await resolveReadPathAsync(path, ctx?.cwd || cwd);
						if (aborted) return;
						// Check if file exists and is readable.
						await ops.access(absolutePath);
						if (aborted) return;
						const mimeType = ops.detectImageMimeType ? await ops.detectImageMimeType(absolutePath) : undefined;
						let content: (TextContent | ImageContent)[];
						let details: ReadToolDetails | undefined;
						let structuredContent: ReadToolOutput;
						if (mimeType) {
							// Read image as binary.
							const buffer = await ops.readFile(absolutePath);
							const processed = await processImage(buffer, mimeType, {
								autoResizeImages,
								resizeOptions: ctx?.model?.inputLimits?.images?.resize ?? fallbackResizeOptions,
							});
							if (!processed.ok) {
								const textNote = `Read image file [${mimeType}]\n${processed.message}`;
								content = [{ type: "text", text: textNote }];
							} else {
								let textNote = `Read image file [${processed.mimeType}]`;
								if (processed.hints.length > 0) textNote += `\n${processed.hints.join("\n")}`;
								content = [
									{ type: "text", text: textNote },
									{ type: "image", data: processed.data, mimeType: processed.mimeType },
								];
								if (ctx?.model && !ctx.model.input.includes("image")) {
									details = { imageUnsupportedByModel: ctx.model.id };
								}
							}
							structuredContent = toReadOutput(content);
						} else {
							// Read text content. Convert offset from 1-indexed input to 0-indexed line access.
							const startLine = offset ? Math.max(0, offset - 1) : 0;
							const startLineDisplay = startLine + 1;
							const { totalFileLines, truncation, scriptText, firstLineBytes } =
								ops.createReadStream && isStreamableRange(offset, limit)
									? await selectLinesFromStream(
											ops.createReadStream(absolutePath, { signal }),
											startLine,
											limit,
											signal,
										)
									: selectLinesFromBuffer(await ops.readFile(absolutePath), startLine, limit);
							if (aborted) return;
							// Check if offset is out of bounds.
							if (startLine >= totalFileLines) {
								throw new Error(`Offset ${offset} is beyond end of file (${totalFileLines} lines total)`);
							}
							// A user-specified limit is honored before truncation.
							const userLimitedLines =
								limit === undefined ? undefined : Math.min(startLine + limit, totalFileLines) - startLine;
							let outputText: string;
							if (truncation.firstLineExceedsLimit) {
								// First line alone exceeds the byte limit. Point the model at a bash fallback.
								const firstLineSize = formatSize(firstLineBytes);
								outputText = `[Line ${startLineDisplay} is ${firstLineSize}, exceeds ${formatSize(DEFAULT_MAX_BYTES)} limit. Use bash: sed -n '${startLineDisplay}p' ${path} | head -c ${DEFAULT_MAX_BYTES}]`;
								details = { truncation };
							} else if (truncation.truncated) {
								// Truncation occurred. Build an actionable continuation notice.
								const endLineDisplay = startLineDisplay + truncation.outputLines - 1;
								const nextOffset = endLineDisplay + 1;
								outputText = truncation.content;
								if (truncation.truncatedBy === "lines") {
									outputText += `\n\n[Showing lines ${startLineDisplay}-${endLineDisplay} of ${totalFileLines}. Use offset=${nextOffset} to continue.]`;
								} else {
									outputText += `\n\n[Showing lines ${startLineDisplay}-${endLineDisplay} of ${totalFileLines} (${formatSize(DEFAULT_MAX_BYTES)} limit). Use offset=${nextOffset} to continue.]`;
								}
								details = { truncation };
							} else if (userLimitedLines !== undefined && startLine + userLimitedLines < totalFileLines) {
								// User-specified limit stopped early, but the file still has more content.
								const remaining = totalFileLines - (startLine + userLimitedLines);
								const nextOffset = startLine + userLimitedLines + 1;
								outputText = `${truncation.content}\n\n[${remaining} more lines in file. Use offset=${nextOffset} to continue.]`;
							} else {
								// No truncation and no remaining user-limited content.
								outputText = truncation.content;
							}
							content = [{ type: "text", text: outputText }];
							structuredContent = scriptText;
						}

						if (aborted) return;
						signal?.removeEventListener("abort", onAbort);
						resolve({ content, details, structuredContent });
					} catch (error: any) {
						signal?.removeEventListener("abort", onAbort);
						if (!aborted) reject(error);
					}
				})();
			});
		},
		...readRenderers,
	};
}

export function createReadTool(cwd: string, options?: ReadToolOptions): TypeBoxAgentTool<typeof readSchema> {
	return wrapToolDefinition(createReadToolDefinition(cwd, options));
}
