/**
 * Server-Sent Events parsing utilities.
 */

export interface SseEvent {
    event: string;
    data: string;
}

/**
 * Parse an SSE response body into events.
 *
 * Handles partial frames split across chunks and multi-line ``data:`` fields.
 *
 * @param body - Fetch response body
 * @returns Async generator of SSE events
 */
export async function* parseSseStream(body: ReadableStream<Uint8Array>): AsyncGenerator<SseEvent> {
    const reader = body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';

    try {
        while (true) {
            const { value, done } = await reader.read();
            if (done) break;
            buffer += decoder.decode(value, { stream: true });
            buffer = buffer.replace(/\r\n/g, '\n');

            let boundary = buffer.indexOf('\n\n');
            while (boundary !== -1) {
                const frame = buffer.slice(0, boundary);
                buffer = buffer.slice(boundary + 2);
                const parsed = parseFrame(frame);
                if (parsed) yield parsed;
                boundary = buffer.indexOf('\n\n');
            }
        }

        buffer += decoder.decode();
        if (buffer.trim()) {
            const parsed = parseFrame(buffer.replace(/\r\n/g, '\n'));
            if (parsed) yield parsed;
        }
    } finally {
        reader.releaseLock();
    }
}

/**
 * Parse a single SSE frame.
 */
function parseFrame(frame: string): SseEvent | null {
    let event = 'message';
    const dataLines: string[] = [];

    for (const rawLine of frame.split('\n')) {
        const line = rawLine.trimEnd();
        if (!line || line.startsWith(':')) continue;
        if (line.startsWith('event:')) {
            event = line.slice(6).trim();
        } else if (line.startsWith('data:')) {
            dataLines.push(line.slice(5).trimStart());
        }
    }

    if (dataLines.length === 0) return null;
    return { event, data: dataLines.join('\n') };
}
