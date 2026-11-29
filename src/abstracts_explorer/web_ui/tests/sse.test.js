/**
 * Tests for the SSE parsing utility.
 */

import { TextDecoder, TextEncoder } from 'util';
import { parseSseStream } from '../static/modules/utils/sse.js';

global.TextDecoder = TextDecoder;
global.TextEncoder = TextEncoder;

function bodyFromChunks(chunks) {
    let index = 0;
    return {
        getReader() {
            return {
                async read() {
                    if (index >= chunks.length) {
                        return { value: undefined, done: true };
                    }
                    return { value: new TextEncoder().encode(chunks[index++]), done: false };
                },
                releaseLock() {}
            };
        }
    };
}

async function collect(chunks) {
    const events = [];
    for await (const event of parseSseStream(bodyFromChunks(chunks))) {
        events.push(event);
    }
    return events;
}

describe('parseSseStream', () => {
    it('parses frames split across chunks', async () => {
        const events = await collect([
            'event: start\ndata: {"message":"hi"}\n\n',
            'event: tok',
            'en\ndata: {"text":"Hello"}\n\n'
        ]);
        expect(events).toEqual([
            { event: 'start', data: '{"message":"hi"}' },
            { event: 'token', data: '{"text":"Hello"}' }
        ]);
    });

    it('joins multi-line data fields', async () => {
        const events = await collect(['event: final\ndata: {"a":1,\ndata: "b":2}\n\n']);
        expect(events).toHaveLength(1);
        expect(JSON.parse(events[0].data)).toEqual({ a: 1, b: 2 });
    });

    it('ignores comments and blank frames', async () => {
        const events = await collect([': keepalive\n\n', 'event: token\ndata: {}\n\n']);
        expect(events).toEqual([{ event: 'token', data: '{}' }]);
    });
});
