/**
 * Tests for chat module
 */

import { jest } from '@jest/globals';
import { TextDecoder, TextEncoder } from 'util';

global.TextDecoder = TextDecoder;
global.TextEncoder = TextEncoder;

// Mock dependencies
global.fetch = jest.fn();
global.marked = { parse: jest.fn((text) => text), use: jest.fn() };
global.Plotly = { newPlot: jest.fn() };

import { sendChatMessage, displayChatPapers, addChatMessage, resetChat, renderChatVisualizations, openPapersModal, closePapersModal, handleChatFeedback, buildMcpToolsHintHtml, removeMcpToolsHint, initMcpToolsHint, initMonitoringConsent, _resetChatState } from '../static/modules/chat.js';
import * as State from '../static/modules/state.js';

function sseResponse(events) {
    const chunks = events.map(({ event, data }) => `event: ${event}\ndata: ${JSON.stringify(data)}\n\n`);
    let index = 0;
    return {
        ok: true,
        status: 200,
        body: {
            getReader() {
                return {
                    async read() {
                        if (index >= chunks.length) return { value: undefined, done: true };
                        return { value: new TextEncoder().encode(chunks[index++]), done: false };
                    },
                    releaseLock() {}
                };
            }
        }
    };
}

function finalResponse(payload, events = []) {
    return sseResponse([...events, { event: 'final', data: payload }]);
}

function streamError(message) {
    return sseResponse([{ event: 'error', data: { message } }]);
}

describe('Chat Module', () => {
    beforeEach(() => {
        jest.clearAllMocks();
        localStorage.clear();
        delete window.readOnly;
        _resetChatState();
        document.body.innerHTML = `
            <input id="chat-input" value="test message" />
            <select id="n-papers"><option value="3" selected>3</option></select>
            <select id="chat-session-filter" multiple>
                <option value="Session 1" selected>Session 1</option>
            </select>
            <select id="year-selector"><option value="2025">2025</option></select>
            <select id="conference-selector"><option value="">All</option></select>
            <div id="chat-messages"></div>
            <div id="chat-papers"></div>
            <div id="papers-modal" class="hidden"></div>
            <div id="papers-modal-content"></div>
            <div id="mobile-papers-btn-wrapper" class="hidden"></div>
            <span id="mobile-papers-count"></span>
        `;
    });

    describe('sendChatMessage', () => {
        it('should not send empty message', async () => {
            document.getElementById('chat-input').value = '  ';
            
            await sendChatMessage();
            
            expect(global.fetch).not.toHaveBeenCalled();
        });

        it('should add user message to chat', async () => {
            global.fetch.mockResolvedValueOnce(finalResponse({
                response: 'AI response',
                papers: [],
                metadata: {}
            }));

            await sendChatMessage();

            const messages = document.getElementById('chat-messages');
            expect(messages.innerHTML).toContain('test message');
        });

        it('should clear input after sending', async () => {
            global.fetch.mockResolvedValueOnce(finalResponse({
                response: 'AI response',
                papers: []
            }));

            const input = document.getElementById('chat-input');
            await sendChatMessage();

            expect(input.value).toBe('');
        });

        it('should send correct request', async () => {
            global.fetch.mockResolvedValueOnce(finalResponse({
                response: 'OK',
                papers: []
            }));

            await sendChatMessage();

            expect(global.fetch).toHaveBeenCalledWith(
                '/api/chat',
                expect.objectContaining({
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' }
                })
            );

            const body = JSON.parse(global.fetch.mock.calls[0][1].body);
            expect(body.message).toBe('test message');
            expect(body.n_papers).toBe(3);
        });

        it('should include interesting paper priorities in the request', async () => {
            localStorage.setItem('paperPriorities', JSON.stringify({
                paper1: { priority: 5, searchTerm: 'llms' }
            }));
            State.loadPriorities();

            global.fetch.mockResolvedValueOnce(finalResponse({
                response: 'OK',
                papers: []
            }));

            await sendChatMessage();

            const body = JSON.parse(global.fetch.mock.calls[0][1].body);
            expect(body.paper_priorities).toEqual({
                paper1: { priority: 5, searchTerm: 'llms' }
            });
        });

        it('should render streamed tokens and final metadata', async () => {
            const chunks = [
                'event: tool\ndata: {"phase":"start","name":"search_papers"}\n\n',
                'event: token\ndata: {"text":"Hello"}\n\n',
                'event: final\ndata: {"response":"Hello world","papers":[],"metadata":{}}\n\n'
            ];
            let index = 0;
            global.fetch.mockResolvedValueOnce({
                ok: true,
                status: 200,
                body: {
                    getReader() {
                        return {
                            async read() {
                                if (index >= chunks.length) return { value: undefined, done: true };
                                return { value: new TextEncoder().encode(chunks[index++]), done: false };
                            },
                            releaseLock() {}
                        };
                    }
                }
            });

            await sendChatMessage();

            const messages = document.getElementById('chat-messages');
            expect(messages.innerHTML).toContain('Hello world');
        });

        it('should handle error response', async () => {
            global.fetch.mockResolvedValueOnce(streamError('Chat error'));

            await sendChatMessage();

            const messages = document.getElementById('chat-messages');
            expect(messages.innerHTML).toContain('Chat error');
        });

        it('should show a friendly message for a gateway timeout', async () => {
            global.fetch.mockResolvedValueOnce({
                ok: false,
                status: 504,
                json: async () => {
                    throw new SyntaxError('Unexpected token <');
                }
            });

            await sendChatMessage();

            const messages = document.getElementById('chat-messages');
            expect(messages.innerHTML).toContain('The server took too long to respond');
        });

        it('should set current search term', async () => {
            State.setCurrentSearchTerm('');
            global.fetch.mockResolvedValueOnce(finalResponse({
                response: 'OK',
                papers: []
            }));

            await sendChatMessage();

            expect(State.getCurrentSearchTerm()).toBe('test message');
        });
    });

    describe('displayChatPapers', () => {
        it('should show empty state when no papers', () => {
            displayChatPapers([]);

            const papers = document.getElementById('chat-papers');
            expect(papers.innerHTML).toContain('No papers found');
        });

        it('should display papers with metadata', () => {
            const testPapers = [
                {
                    uid: 'p1',
                    title: 'Test Paper',
                    authors: ['Author 1'],
                    abstract: 'Test abstract'
                }
            ];
            const metadata = {
                rewritten_query: 'optimized query',
                retrieved_new_papers: true
            };

            displayChatPapers(testPapers, metadata);

            const papers = document.getElementById('chat-papers');
            expect(papers.innerHTML).toContain('optimized query');
            expect(papers.innerHTML).toContain('Test Paper');
        });

        it('should show cache status', () => {
            const testPapers = [{ uid: 'p1', title: 'Paper', authors: [] }];
            const metadata = {
                rewritten_query: 'query',
                retrieved_new_papers: false
            };

            displayChatPapers(testPapers, metadata);

            const papers = document.getElementById('chat-papers');
            expect(papers.innerHTML).toContain('Using cached papers');
        });

        it('should use citation_number for the card number and anchor', () => {
            displayChatPapers([{ uid: 'p1', title: 'Paper', authors: [], citation_number: 4 }]);

            const papers = document.getElementById('chat-papers');
            expect(papers.innerHTML).toContain('#4');
            expect(papers.innerHTML).toContain('id="paper-4"');
        });
    });

    describe('addChatMessage', () => {
        it('should add user message', () => {
            const messageId = addChatMessage('User text', 'user');

            expect(messageId).toMatch(/^msg-\d+$/);
            const messages = document.getElementById('chat-messages');
            expect(messages.innerHTML).toContain('User text');
        });

        it('should add assistant message', () => {
            addChatMessage('Assistant text', 'assistant');

            const messages = document.getElementById('chat-messages');
            expect(messages.innerHTML).toContain('Assistant text');
        });

        it('should show loading indicator', () => {
            addChatMessage('Loading...', 'assistant', true);

            const messages = document.getElementById('chat-messages');
            expect(messages.innerHTML).toContain('spinner');
        });

        it('should escape HTML in user messages', () => {
            addChatMessage('<script>alert("xss")</script>', 'user');

            const messages = document.getElementById('chat-messages');
            expect(messages.innerHTML).not.toContain('<script>');
            expect(messages.innerHTML).toContain('&lt;script&gt;');
        });
    });

    describe('resetChat', () => {
        it('should call reset endpoint', async () => {
            global.fetch.mockResolvedValueOnce({ ok: true });

            await resetChat();

            expect(global.fetch).toHaveBeenCalledWith(
                '/api/chat/reset',
                expect.objectContaining({ method: 'POST' })
            );
        });

        it('should clear chat messages', async () => {
            document.getElementById('chat-messages').innerHTML = '<div>Old message</div>';
            global.fetch.mockResolvedValueOnce({ ok: true });

            await resetChat();

            const messages = document.getElementById('chat-messages');
            expect(messages.innerHTML).not.toContain('Old message');
        });

        it('should add reset confirmation message', async () => {
            global.fetch.mockResolvedValueOnce({ ok: true });

            await resetChat();

            const messages = document.getElementById('chat-messages');
            expect(messages.innerHTML).toContain('Conversation reset');
        });

        it('should disable the chat input while reset is in flight', async () => {
            let resolveReset;
            global.fetch.mockImplementationOnce(() => new Promise((resolve) => { resolveReset = resolve; }));
            const input = document.getElementById('chat-input');

            const pendingReset = resetChat();
            expect(input.disabled).toBe(true);

            resolveReset({ ok: true });
            await pendingReset;

            expect(input.disabled).toBe(false);
        });

        it('should not overwrite a message sent while reset is in flight', async () => {
            let resolveReset;
            global.fetch.mockImplementationOnce(() => new Promise((resolve) => { resolveReset = resolve; }));
            document.getElementById('chat-messages').innerHTML = '<div>Old message</div>';

            const pendingReset = resetChat();

            // Simulate a send that bypasses the disabled input (e.g. programmatic).
            const input = document.getElementById('chat-input');
            input.disabled = false;
            input.value = 'new question';
            global.fetch.mockResolvedValueOnce(finalResponse({ response: 'New answer', papers: [], metadata: {} }));
            await sendChatMessage();

            resolveReset({ ok: true });
            await pendingReset;

            const html = document.getElementById('chat-messages').innerHTML;
            expect(html).toContain('New answer');
            expect(html).not.toContain('Conversation reset');
        });
    });

    describe('renderChatVisualizations', () => {
        beforeEach(() => {
            global.Plotly = { newPlot: jest.fn(), restyle: jest.fn() };
        });

        it('should render topic evolution chart', () => {
            const visualizations = [{
                type: 'topic_evolution',
                topics: ['transformers'],
                conference_data: {
                    'transformers': {
                        'NeurIPS': {
                            year_relative: { '2022': 2.5, '2023': 4.0, '2024': 5.0 },
                            year_counts: { '2022': 5, '2023': 10, '2024': 15 }
                        }
                    }
                }
            }];

            renderChatVisualizations(visualizations);

            expect(global.Plotly.newPlot).toHaveBeenCalledTimes(1);
            const [plotId, traces, layout] = global.Plotly.newPlot.mock.calls[0];
            expect(plotId).toMatch(/^chat-plot-/);
            expect(traces).toHaveLength(1);
            expect(traces[0].x).toEqual([2022, 2023, 2024]);
            expect(traces[0].y).toEqual([2.5, 4.0, 5.0]);
            expect(traces[0].type).toBe('scatter');
            expect(traces[0].mode).toBe('lines+markers');
            expect(traces[0].name).toBe('NeurIPS');
            expect(layout.title.text).toContain('transformers');
            expect(layout.title.text).toContain('NeurIPS');
            expect(layout.xaxis.title.text).toContain('Year');
            expect(layout.xaxis.type).toBe('linear');
            expect(layout.yaxis.title.text).toContain('Percentage');

            const legend = document.getElementById(`${plotId}-legend`);
            expect(legend).not.toBeNull();
            expect(legend.classList.contains('hidden')).toBe(true);
        });

        it('should render multiple topics in the same chart', () => {
            const visualizations = [{
                type: 'topic_evolution',
                topics: ['transformers', 'reinforcement learning'],
                conference_data: {
                    'transformers': {
                        'NeurIPS': {
                            year_relative: { '2022': 2.5, '2023': 4.0 },
                            year_counts: { '2022': 5, '2023': 10 }
                        }
                    },
                    'reinforcement learning': {
                        'NeurIPS': {
                            year_relative: { '2022': 6.0, '2023': 3.2 },
                            year_counts: { '2022': 12, '2023': 8 }
                        }
                    }
                }
            }];

            renderChatVisualizations(visualizations);

            expect(global.Plotly.newPlot).toHaveBeenCalledTimes(1);
            const [plotId, traces, layout] = global.Plotly.newPlot.mock.calls[0];
            expect(traces).toHaveLength(2);
            expect(traces[0].name).toBe('transformers');
            expect(traces[0].x).toEqual([2022, 2023]);
            expect(traces[0].y).toEqual([2.5, 4.0]);
            expect(traces[1].name).toBe('reinforcement learning');
            expect(traces[1].x).toEqual([2022, 2023]);
            expect(traces[1].y).toEqual([6.0, 3.2]);
            expect(layout.title.text).toContain('transformers');
            expect(layout.title.text).toContain('reinforcement learning');
            expect(layout.showlegend).toBe(false);

            const legend = document.getElementById(`${plotId}-legend`);
            expect(legend.classList.contains('hidden')).toBe(false);
            const items = legend.querySelectorAll('button');
            expect(items).toHaveLength(2);
            expect(items[0].textContent).toContain('transformers');
            expect(items[1].textContent).toContain('reinforcement learning');
        });

        it('should render multiple topics across multiple conferences', () => {
            const visualizations = [{
                type: 'topic_evolution',
                topics: ['transformers', 'reinforcement learning'],
                conference_data: {
                    'transformers': {
                        'NeurIPS': {
                            year_relative: { '2022': 2.5, '2023': 4.0 },
                        },
                        'ICLR': {
                            year_relative: { '2022': 1.8, '2023': 3.5 },
                        }
                    },
                    'reinforcement learning': {
                        'NeurIPS': {
                            year_relative: { '2022': 6.0, '2023': 3.2 },
                        },
                        'ICLR': {
                            year_relative: { '2022': 5.0, '2023': 2.8 },
                        }
                    }
                }
            }];

            renderChatVisualizations(visualizations);

            expect(global.Plotly.newPlot).toHaveBeenCalledTimes(1);
            const [plotId, traces, layout] = global.Plotly.newPlot.mock.calls[0];
            // 2 topics × 2 conferences = 4 traces
            expect(traces).toHaveLength(4);
            expect(traces[0].name).toBe('transformers (NeurIPS)');
            expect(traces[0].x).toEqual([2022, 2023]);
            expect(traces[0].y).toEqual([2.5, 4.0]);
            expect(traces[1].name).toBe('transformers (ICLR)');
            expect(traces[1].x).toEqual([2022, 2023]);
            expect(traces[1].y).toEqual([1.8, 3.5]);
            expect(traces[2].name).toBe('reinforcement learning (NeurIPS)');
            expect(traces[3].name).toBe('reinforcement learning (ICLR)');
            expect(layout.title.text).toContain('transformers');
            expect(layout.title.text).toContain('reinforcement learning');
            expect(layout.title.text).toContain('NeurIPS');
            expect(layout.title.text).toContain('ICLR');
            expect(layout.showlegend).toBe(false);

            const legend = document.getElementById(`${plotId}-legend`);
            expect(legend.querySelectorAll('button')).toHaveLength(4);
        });

        it('should toggle traces from the HTML legend', () => {
            const visualizations = [{
                type: 'topic_evolution',
                topics: ['transformers', 'reinforcement learning'],
                conference_data: {
                    'transformers': {
                        'NeurIPS': { year_relative: { '2022': 2.5, '2023': 4.0 } }
                    },
                    'reinforcement learning': {
                        'NeurIPS': { year_relative: { '2022': 6.0, '2023': 3.2 } }
                    }
                }
            }];

            renderChatVisualizations(visualizations);

            const [plotId, traces] = global.Plotly.newPlot.mock.calls[0];
            const legend = document.getElementById(`${plotId}-legend`);
            const firstItem = legend.querySelectorAll('button')[0];

            firstItem.click();
            expect(traces[0].visible).toBe('legendonly');
            expect(global.Plotly.restyle).toHaveBeenLastCalledWith(plotId, { visible: 'legendonly' }, [0]);

            firstItem.click();
            expect(traces[0].visible).toBe(true);
            expect(global.Plotly.restyle).toHaveBeenLastCalledWith(plotId, { visible: true }, [0]);
        });

        it('should render cluster visualization chart', () => {
            const visualizations = [{
                type: 'cluster_visualization',
                points: [
                    { x: 1.0, y: 2.0, cluster: 0, title: 'Paper A' },
                    { x: 3.0, y: 4.0, cluster: 1, title: 'Paper B' },
                    { x: 1.5, y: 2.5, cluster: 0, title: 'Paper C' }
                ],
                statistics: { n_clusters: 2, total_papers: 3 }
            }];

            renderChatVisualizations(visualizations);

            expect(global.Plotly.newPlot).toHaveBeenCalledTimes(1);
            const [plotId, traces, layout] = global.Plotly.newPlot.mock.calls[0];
            expect(plotId).toMatch(/^chat-plot-/);
            // Two clusters plus one cluster-center star trace
            expect(traces).toHaveLength(3);
            expect(traces[2].marker.symbol).toBe('star');
            expect(traces[2].x).toEqual([1.25, 3.0]);
            expect(traces[2].y).toEqual([2.25, 4.0]);
            expect(traces[2].text).toEqual(['Cluster 0', 'Cluster 1']);
            expect(traces[2].hovertemplate).toContain('papers');
            expect(traces[2].showlegend).toBe(false);
            expect(layout.title).toContain('3 papers');
            expect(layout.title).toContain('2 clusters');
            expect(layout.showlegend).toBe(false);
        });

        it('should use forwarded centers and labels for cluster stars', () => {
            const visualizations = [{
                type: 'cluster_visualization',
                points: [
                    { x: 1.0, y: 2.0, cluster: 0, title: 'Paper A' },
                    { x: 3.0, y: 4.0, cluster: 1, title: 'Paper B' }
                ],
                statistics: { n_clusters: 2, total_papers: 2 },
                cluster_centers: {
                    '0': { x: 10.0, y: 20.0 },
                    '1': { x: 30.0, y: 40.0 }
                },
                cluster_labels: { '0': 'Machine Learning', '1': 'NLP' },
                cluster_descriptions: { '0': 'ML papers', '1': 'NLP papers' }
            }];

            renderChatVisualizations(visualizations);

            const traces = global.Plotly.newPlot.mock.calls[0][1];
            const starTrace = traces[traces.length - 1];
            expect(starTrace.marker.symbol).toBe('star');
            expect(starTrace.x).toEqual([10.0, 30.0]);
            expect(starTrace.y).toEqual([20.0, 40.0]);
            expect(starTrace.text).toEqual(['Machine Learning', 'NLP']);
            expect(starTrace.hovertemplate).toContain('%{customdata.description}');
            expect(starTrace.customdata).toEqual([
                { size: 1, description: 'ML papers' },
                { size: 1, description: 'NLP papers' }
            ]);
        });

        it('should render multiple visualizations', () => {
            const visualizations = [
                {
                    type: 'topic_evolution',
                    topics: ['rl'],
                    conference_data: {
                        'rl': {
                            'ICML': { year_relative: { '2023': 3.0 }, year_counts: { '2023': 3 } }
                        }
                    }
                },
                { type: 'cluster_visualization', points: [{ x: 0, y: 0, cluster: 0 }], statistics: {} }
            ];

            renderChatVisualizations(visualizations);

            expect(global.Plotly.newPlot).toHaveBeenCalledTimes(2);
        });

        it('should add chart message elements to chat', () => {
            const visualizations = [{
                type: 'topic_evolution',
                topics: ['gnn'],
                conference_data: {
                    'gnn': {
                        'NeurIPS': { year_relative: { '2023': 2.0 }, year_counts: { '2023': 2 } }
                    }
                }
            }];

            renderChatVisualizations(visualizations);

            const messages = document.getElementById('chat-messages');
            expect(messages.querySelectorAll('.chat-message').length).toBe(1);
            expect(messages.innerHTML).toContain('fa-chart-line');
        });

        it('should skip cluster chart when points array is empty', () => {
            const visualizations = [{
                type: 'cluster_visualization',
                points: [],
                statistics: {}
            }];

            renderChatVisualizations(visualizations);

            // Plotly should not be called for empty points
            expect(global.Plotly.newPlot).not.toHaveBeenCalled();
        });

        it('should handle cluster_id key in points', () => {
            const visualizations = [{
                type: 'cluster_visualization',
                points: [
                    { x: 1.0, y: 2.0, cluster_id: 5, title: 'Paper X' }
                ],
                statistics: { n_clusters: 1, total_papers: 1 }
            }];

            renderChatVisualizations(visualizations);

            expect(global.Plotly.newPlot).toHaveBeenCalledTimes(1);
            const traces = global.Plotly.newPlot.mock.calls[0][1];
            // One document trace plus one cluster-center star trace
            expect(traces).toHaveLength(2);
            expect(traces[0].name).toBe('Cluster 5');
            expect(traces[1].marker.symbol).toBe('star');
            expect(traces[1].x).toEqual([1.0]);
            expect(traces[1].y).toEqual([2.0]);
        });
    });

    describe('sendChatMessage with visualizations', () => {
        it('should render visualizations from response', async () => {
            global.fetch.mockResolvedValueOnce(finalResponse({
                response: 'Topic evolution analysis',
                papers: [],
                metadata: {},
                visualizations: [{
                    type: 'topic_evolution',
                    topics: ['attention'],
                    conference_data: {
                        'attention': {
                            'NeurIPS': { year_relative: { '2023': 5.0 }, year_counts: { '2023': 5 } }
                        }
                    }
                }]
            }));

            await sendChatMessage();

            expect(global.Plotly.newPlot).toHaveBeenCalledTimes(1);
        });

        it('should not call Plotly when no visualizations', async () => {
            global.fetch.mockResolvedValueOnce(finalResponse({
                response: 'Just text',
                papers: [],
                metadata: {},
                visualizations: []
            }));

            await sendChatMessage();

            expect(global.Plotly.newPlot).not.toHaveBeenCalled();
        });
    });

    describe('displayChatPapers - mobile modal sync', () => {
        it('should populate papers-modal-content alongside chat-papers', () => {
            const papers = [{ uid: 'p1', title: 'Modal Paper', authors: [] }];
            displayChatPapers(papers);

            const modalContent = document.getElementById('papers-modal-content');
            expect(modalContent.innerHTML).toContain('Modal Paper');
        });

        it('should show mobile papers button when papers are loaded', () => {
            const papers = [{ uid: 'p1', title: 'Paper', authors: [] }];
            displayChatPapers(papers);

            const btn = document.getElementById('mobile-papers-btn-wrapper');
            expect(btn.classList.contains('hidden')).toBe(false);
        });

        it('should update mobile papers count', () => {
            const papers = [
                { uid: 'p1', title: 'Paper 1', authors: [] },
                { uid: 'p2', title: 'Paper 2', authors: [] }
            ];
            displayChatPapers(papers);

            const count = document.getElementById('mobile-papers-count');
            expect(count.textContent).toBe('2');
        });

        it('should hide mobile papers button when no papers', () => {
            // First show it
            const papers = [{ uid: 'p1', title: 'Paper', authors: [] }];
            displayChatPapers(papers);
            expect(document.getElementById('mobile-papers-btn-wrapper').classList.contains('hidden')).toBe(false);

            // Then clear it
            displayChatPapers([]);
            expect(document.getElementById('mobile-papers-btn-wrapper').classList.contains('hidden')).toBe(true);
        });
    });

    describe('openPapersModal / closePapersModal', () => {
        it('should show the papers modal', () => {
            openPapersModal();
            const modal = document.getElementById('papers-modal');
            expect(modal.classList.contains('hidden')).toBe(false);
            expect(modal.classList.contains('flex')).toBe(true);
        });

        it('should hide the papers modal', () => {
            openPapersModal();
            closePapersModal();
            const modal = document.getElementById('papers-modal');
            expect(modal.classList.contains('hidden')).toBe(true);
            expect(modal.classList.contains('flex')).toBe(false);
        });
    });

    describe('resetChat - mobile modal', () => {
        it('should hide mobile papers button on reset', async () => {
            // Show the button first
            const papers = [{ uid: 'p1', title: 'Paper', authors: [] }];
            displayChatPapers(papers);
            expect(document.getElementById('mobile-papers-btn-wrapper').classList.contains('hidden')).toBe(false);

            global.fetch.mockResolvedValueOnce({ ok: true });
            await resetChat();

            expect(document.getElementById('mobile-papers-btn-wrapper').classList.contains('hidden')).toBe(true);
        });

        it('should clear papers-modal-content on reset', async () => {
            const papers = [{ uid: 'p1', title: 'Paper', authors: [] }];
            displayChatPapers(papers);
            expect(document.getElementById('papers-modal-content').innerHTML).toContain('Paper');

            global.fetch.mockResolvedValueOnce({ ok: true });
            await resetChat();

            expect(document.getElementById('papers-modal-content').innerHTML).not.toContain('Paper');
        });
    });

    describe('addChatMessage - feedback buttons', () => {
        it('should show feedback buttons on assistant messages', () => {
            addChatMessage('Test response', 'assistant');

            const messages = document.getElementById('chat-messages');
            expect(messages.innerHTML).toContain('chat-feedback-buttons');
            expect(messages.innerHTML).toContain('fa-thumbs-up');
            expect(messages.innerHTML).toContain('fa-thumbs-down');
            expect(messages.innerHTML).toContain('Helpful?');
        });

        it('should not show feedback buttons on user messages', () => {
            addChatMessage('User question', 'user');

            const messages = document.getElementById('chat-messages');
            expect(messages.innerHTML).not.toContain('chat-feedback-buttons');
            expect(messages.innerHTML).not.toContain('fa-thumbs-up');
        });

        it('should not show feedback buttons on loading messages', () => {
            addChatMessage('Thinking...', 'assistant', true);

            const messages = document.getElementById('chat-messages');
            expect(messages.innerHTML).not.toContain('chat-feedback-buttons');
        });

        it('should not show feedback buttons in read-only mode', () => {
            window.readOnly = true;

            addChatMessage('Test response', 'assistant');

            const messages = document.getElementById('chat-messages');
            expect(messages.innerHTML).not.toContain('chat-feedback-buttons');
            expect(messages.innerHTML).not.toContain('fa-thumbs-up');
        });

        it('should have data attributes on feedback buttons', () => {
            const messageId = addChatMessage('Test response', 'assistant');

            const msgDiv = document.getElementById(messageId);
            const upBtn = msgDiv.querySelector('[data-rating="up"]');
            const downBtn = msgDiv.querySelector('[data-rating="down"]');

            expect(upBtn).not.toBeNull();
            expect(downBtn).not.toBeNull();
            expect(upBtn.dataset.msgId).toBe(messageId);
            expect(downBtn.dataset.msgId).toBe(messageId);
        });
    });

    describe('handleChatFeedback', () => {
        beforeEach(() => {
            localStorage.clear();
        });

        async function grantMonitoringConsent() {
            localStorage.setItem('monitoringConsent', JSON.stringify({ granted: true, version: '1' }));
            global.fetch.mockResolvedValueOnce({
                ok: true,
                json: async () => ({ enabled: true, version: '1', granted: false })
            });
            global.fetch.mockResolvedValueOnce({
                ok: true,
                json: async () => ({ success: true, granted: true })
            });
            await initMonitoringConsent();
        }

        it('should do nothing in read-only mode', async () => {
            window.readOnly = true;

            await handleChatFeedback('some-message-id', 'up');

            expect(global.fetch).not.toHaveBeenCalled();
        });

        it('should not send a rating without monitoring consent', async () => {
            const messageId = addChatMessage('Test response', 'assistant');
            const msgDiv = document.getElementById(messageId);
            msgDiv.dataset.conversationId = 'conv-1';
            msgDiv.dataset.turnIndex = '0';

            await handleChatFeedback(messageId, 'up');

            expect(global.fetch).not.toHaveBeenCalled();
            expect(msgDiv.querySelector('.chat-feedback-buttons').textContent).toContain('Thanks for your feedback');
        });

        it('should send a rating to the monitoring endpoint when consent is granted', async () => {
            await grantMonitoringConsent();

            global.fetch.mockResolvedValueOnce({
                ok: true,
                json: async () => ({ success: true, stored: true })
            });

            const messageId = addChatMessage('Test response', 'assistant');
            const msgDiv = document.getElementById(messageId);
            msgDiv.dataset.conversationId = 'conv-1';
            msgDiv.dataset.turnIndex = '2';

            await handleChatFeedback(messageId, 'up');

            const calls = global.fetch.mock.calls.filter(c => c[0] === '/api/monitoring/rating');
            expect(calls.length).toBe(1);
            const body = JSON.parse(calls[0][1].body);
            expect(body).toEqual({ rating: 'up', conversation_id: 'conv-1', turn_index: 2 });
            expect(msgDiv.querySelector('.chat-feedback-buttons').textContent).toContain('Thanks for your feedback');
        });

        it('should show a friendly message when the rating request fails', async () => {
            await grantMonitoringConsent();

            global.fetch.mockResolvedValueOnce({
                ok: false,
                status: 503,
                json: async () => {
                    throw new SyntaxError('Unexpected token <');
                }
            });

            const messageId = addChatMessage('Test response', 'assistant');
            const msgDiv = document.getElementById(messageId);
            msgDiv.dataset.conversationId = 'conv-1';
            msgDiv.dataset.turnIndex = '0';

            await handleChatFeedback(messageId, 'up');

            const text = msgDiv.querySelector('.chat-feedback-buttons').textContent;
            expect(text).toContain('The server is temporarily unavailable');
            expect(text).not.toContain('Unexpected token');
        });
    });

    describe('initMonitoringConsent', () => {
        beforeEach(() => {
            localStorage.clear();
        });

        it('should show the consent modal when no decision is stored', async () => {
            global.fetch.mockResolvedValueOnce({
                ok: true,
                json: async () => ({ enabled: true, version: '1', granted: false })
            });

            await initMonitoringConsent();

            const modal = document.getElementById('monitoring-consent-modal');
            expect(modal).not.toBeNull();
            expect(modal.textContent).toContain('Help improve the assistant');
            expect(modal.textContent).toContain('anonymous placeholders');
        });

        it('should not show the modal when collection is disabled', async () => {
            global.fetch.mockResolvedValueOnce({
                ok: true,
                json: async () => ({ enabled: false, version: '1', granted: false })
            });

            await initMonitoringConsent();

            expect(document.getElementById('monitoring-consent-modal')).toBeNull();
        });

        it('should restore a stored grant and record it server-side', async () => {
            localStorage.setItem('monitoringConsent', JSON.stringify({ granted: true, version: '1' }));
            global.fetch.mockResolvedValueOnce({
                ok: true,
                json: async () => ({ enabled: true, version: '1', granted: false })
            });
            global.fetch.mockResolvedValueOnce({
                ok: true,
                json: async () => ({ success: true, granted: true })
            });

            await initMonitoringConsent();

            expect(document.getElementById('monitoring-consent-modal')).toBeNull();
            const consentCalls = global.fetch.mock.calls.filter(
                c => c[0] === '/api/monitoring/consent' && c[1] && c[1].method === 'POST'
            );
            expect(consentCalls.length).toBe(1);
            expect(JSON.parse(consentCalls[0][1].body)).toEqual({ granted: true, version: '1' });
        });
    });

    describe('MCP tools hint bubble', () => {
        it('buildMcpToolsHintHtml should return HTML with mcp-tools-hint id', () => {
            const html = buildMcpToolsHintHtml();
            expect(html).toContain('id="mcp-tools-hint"');
            expect(html).toContain('specialized tools');
        });

        it('should contain example queries for each MCP tool', () => {
            const html = buildMcpToolsHintHtml();
            // Conference topics
            expect(html).toContain('main topics');
            // Topic evolution
            expect(html).toContain('evolved over the years');
            // Search papers
            expect(html).toContain('reinforcement learning');
            // Topic relevance
            expect(html).toContain('uncertainty quantification');
            // Paper details
            expect(html).toContain('Who are the authors');
            // Interesting papers summary
            expect(html).toContain('papers I marked as interesting');
            expect(html).not.toContain("marked as interesting for ICLR");
            // Interesting papers recommendations
            expect(html).toContain('suggest other papers');
            // Authors to meet
            expect(html).toContain('Who should I meet');
            // ORCID search terms
            expect(html).toContain('ORCID');
            expect(html).toContain('0000-0002-2315-9247');
        });

        it('removeMcpToolsHint should add hide class when hint exists', () => {
            document.getElementById('chat-messages').innerHTML = buildMcpToolsHintHtml();

            removeMcpToolsHint();

            const hint = document.getElementById('mcp-tools-hint');
            expect(hint.classList.contains('mcp-tools-hint-hide')).toBe(true);
        });

        it('removeMcpToolsHint should do nothing when hint does not exist', () => {
            // Should not throw
            removeMcpToolsHint();
        });

        it('sendChatMessage should remove hint on first user message', async () => {
            document.getElementById('chat-messages').innerHTML = buildMcpToolsHintHtml();

            global.fetch.mockResolvedValueOnce(finalResponse({
                response: 'reply',
                papers: [],
                metadata: {}
            }));

            await sendChatMessage();

            const hint = document.getElementById('mcp-tools-hint');
            // Hint should have the hide class (animation pending removal)
            expect(hint.classList.contains('mcp-tools-hint-hide')).toBe(true);
        });

        it('resetChat should re-show the hint', async () => {
            // First remove hint via a chat message
            document.getElementById('chat-messages').innerHTML = buildMcpToolsHintHtml();
            global.fetch.mockResolvedValueOnce(finalResponse({
                response: 'reply',
                papers: [],
                metadata: {}
            }));
            await sendChatMessage();

            // Now reset
            global.fetch.mockResolvedValueOnce({ ok: true });
            await resetChat();

            const hint = document.getElementById('mcp-tools-hint');
            expect(hint).not.toBeNull();
            // Should NOT have hide class
            expect(hint.classList.contains('mcp-tools-hint-hide')).toBe(false);
        });

        it('initMcpToolsHint should insert hint into chat-messages', () => {
            initMcpToolsHint();

            const hint = document.getElementById('mcp-tools-hint');
            expect(hint).not.toBeNull();
            expect(hint.closest('#chat-messages')).not.toBeNull();
        });

        it('initMcpToolsHint should not duplicate hint if already present', () => {
            initMcpToolsHint();
            initMcpToolsHint();

            const hints = document.querySelectorAll('#mcp-tools-hint');
            expect(hints.length).toBe(1);
        });
    });

    describe('feedback highlight animation', () => {
        it('should add feedback-highlight class on first assistant message', () => {
            addChatMessage('First response', 'assistant');

            const feedbackDiv = document.querySelector('.chat-feedback-buttons');
            expect(feedbackDiv.classList.contains('feedback-highlight')).toBe(true);
        });

        it('should not add feedback-highlight class on second assistant message', () => {
            addChatMessage('First response', 'assistant');
            addChatMessage('Second response', 'assistant');

            const feedbackDivs = document.querySelectorAll('.chat-feedback-buttons');
            expect(feedbackDivs[0].classList.contains('feedback-highlight')).toBe(true);
            expect(feedbackDivs[1].classList.contains('feedback-highlight')).toBe(false);
        });

        it('should not add feedback-highlight on user messages', () => {
            addChatMessage('User message', 'user');

            const feedbackDiv = document.querySelector('.feedback-highlight');
            expect(feedbackDiv).toBeNull();
        });

        it('should add feedback-bounce class to buttons on first assistant message', () => {
            addChatMessage('First response', 'assistant');

            const buttons = document.querySelectorAll('.chat-feedback-btn');
            buttons.forEach(btn => {
                expect(btn.classList.contains('feedback-bounce')).toBe(true);
            });
        });

        it('should not add feedback-bounce class to buttons on second assistant message', () => {
            addChatMessage('First response', 'assistant');
            addChatMessage('Second response', 'assistant');

            const allFeedbackDivs = document.querySelectorAll('.chat-feedback-buttons');
            const secondMsgButtons = allFeedbackDivs[1].querySelectorAll('.chat-feedback-btn');
            secondMsgButtons.forEach(btn => {
                expect(btn.classList.contains('feedback-bounce')).toBe(false);
            });
        });

        it('should set staggered animation delay on buttons', () => {
            addChatMessage('First response', 'assistant');

            const buttons = document.querySelectorAll('.chat-feedback-btn');
            expect(buttons[0].style.animationDelay).toBe('0.5s');
            expect(buttons[1].style.animationDelay).toBe('0.65s');
        });

        it('should not add feedback-bounce on user messages', () => {
            addChatMessage('User message', 'user');

            const bounceBtn = document.querySelector('.feedback-bounce');
            expect(bounceBtn).toBeNull();
        });
    });
});
