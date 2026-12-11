/**
 * Chat Module
 *
 * Handles chat functionality including message sending, display,
 * and conversation management.
 */

import { API_BASE, PLOTLY_COLORS } from './utils/constants.js';
import { escapeHtml, getSelectedConference, getSelectedLocation, getSelectedYears } from './utils/dom-utils.js';
import { parseJsonResponse } from './utils/api-utils.js';
import { parseSseStream } from './utils/sse.js';
import { renderEmptyState } from './utils/ui-utils.js';
import { setCurrentSearchTerm, getAllPaperPriorities } from './state.js';
import { formatPaperCard } from './paper-card.js';
import { renderMarkdownWithLatex } from './utils/markdown-utils.js';
import { renderTraceLegend } from './utils/plot-utils.js';
import type { Paper, Visualization, ChatMetadata } from './types.js';
import { ensurePlotly, getPlotly } from './plotly-loader.js';

// Plotly is loaded lazily (and tests inject a global mock). The proxy defers
// resolution to call time so the existing `Plotly.xxx` call sites keep working.
const Plotly: any = new Proxy({}, {
    get(_target, prop) {
        const impl = getPlotly();
        const value = impl[prop];
        return typeof value === 'function' ? value.bind(impl) : value;
    }
});

/** Whether the user has sent at least one chat message in this session. */
let _hasUserSentMessage = false;

/** Whether the feedback highlight animation has already been triggered. */
let _feedbackHighlightShown = false;

/** Monotonically increasing counter used to generate unique message IDs. */
let _messageIdCounter = 0;

/** Controller for the active streaming chat request. */
let _activeChatController: AbortController | null = null;

/** Incremented every time a message is sent; guards against late reset writes. */
let _chatGeneration = 0;

/** localStorage key holding the monitoring consent decision. */
const MONITORING_CONSENT_STORAGE_KEY = 'monitoringConsent';

interface MonitoringConsentState {
    granted: boolean;
    version: string;
}

let _monitoringEnabled = false;
let _monitoringConsentGranted = false;
let _monitoringConsentVersion = '';

function readStoredMonitoringConsent(): MonitoringConsentState | null {
    const raw = localStorage.getItem(MONITORING_CONSENT_STORAGE_KEY);
    if (!raw) return null;
    try {
        const parsed = JSON.parse(raw);
        if (typeof parsed?.granted === 'boolean' && typeof parsed?.version === 'string') {
            return { granted: parsed.granted, version: parsed.version };
        }
    } catch {
        // Ignore malformed stored state.
    }
    return null;
}

function storeMonitoringConsent(state: MonitoringConsentState): void {
    localStorage.setItem(MONITORING_CONSENT_STORAGE_KEY, JSON.stringify(state));
}

async function postMonitoringConsent(granted: boolean, version: string): Promise<any> {
    const response = await fetch(`${API_BASE}/api/monitoring/consent`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ granted, version }),
    });
    return parseJsonResponse(response);
}

function removeMonitoringModal(): void {
    document.getElementById('monitoring-consent-modal')?.remove();
}

async function decideMonitoringConsent(granted: boolean, version: string): Promise<void> {
    storeMonitoringConsent({ granted, version });
    _monitoringConsentGranted = granted;
    try {
        await postMonitoringConsent(granted, version);
    } catch (error) {
        console.warn('Could not record monitoring consent', error);
    }
}

function showMonitoringConsentModal(version: string): void {
    removeMonitoringModal();
    const overlay = document.createElement('div');
    overlay.id = 'monitoring-consent-modal';
    overlay.className = 'fixed inset-0 z-50 flex items-center justify-center bg-black/50 p-4';
    overlay.innerHTML = `
        <div class="bg-white dark:bg-gray-800 rounded-lg shadow-xl max-w-lg w-full p-6">
            <h3 class="text-lg font-semibold text-gray-800 dark:text-gray-100 mb-3">Help improve the assistant</h3>
            <p class="text-sm text-gray-600 dark:text-gray-300 mb-3">
                With your permission, we store your chat messages, the assistant's answers, and the
                input-filter classification so we can improve the service and train better models.
            </p>
            <ul class="text-sm text-gray-600 dark:text-gray-300 mb-4 space-y-1 list-disc pl-5">
                <li>Personal data is automatically replaced with anonymous placeholders before storage.</li>
                <li>Your name, email address and other personal identifiers are never stored.</li>
                <li>You can stop sharing and delete your captured conversations at any time.</li>
            </ul>
            <p class="text-xs text-gray-500 dark:text-gray-400 mb-4">
                You can keep using the assistant without sharing your data.
            </p>
            <div class="flex justify-end gap-3">
                <button data-consent="decline"
                    class="px-4 py-2 rounded-lg bg-gray-200 dark:bg-gray-700 text-gray-800 dark:text-gray-100">
                    Decline
                </button>
                <button data-consent="accept"
                    class="px-4 py-2 rounded-lg bg-purple-600 text-white hover:bg-purple-700">
                    Share and continue
                </button>
            </div>
        </div>
    `;
    document.body.appendChild(overlay);

    overlay.querySelector('[data-consent="accept"]')?.addEventListener('click', () => {
        removeMonitoringModal();
        void decideMonitoringConsent(true, version);
    });
    overlay.querySelector('[data-consent="decline"]')?.addEventListener('click', () => {
        removeMonitoringModal();
        void decideMonitoringConsent(false, version);
    });
}

/**
 * Initialise the monitoring consent prompt on chat load.
 */
export async function initMonitoringConsent(): Promise<void> {
    try {
        const response = await fetch(`${API_BASE}/api/monitoring/consent`);
        const state = await parseJsonResponse(response);
        _monitoringEnabled = Boolean(state?.enabled);
        _monitoringConsentVersion = typeof state?.version === 'string' ? state.version : '';
        const button = document.getElementById('monitoring-privacy-btn');
        if (!_monitoringEnabled) {
            button?.classList.add('hidden');
            return;
        }
        button?.classList.remove('hidden');

        const stored = readStoredMonitoringConsent();
        if (stored && stored.version === _monitoringConsentVersion) {
            _monitoringConsentGranted = stored.granted;
            if (stored.granted) {
                try {
                    await postMonitoringConsent(true, _monitoringConsentVersion);
                } catch (error) {
                    console.warn('Could not restore monitoring consent', error);
                }
            }
            return;
        }

        showMonitoringConsentModal(_monitoringConsentVersion);
    } catch (error) {
        console.warn('Monitoring consent initialisation failed', error);
    }
}

/**
 * Show the privacy settings dialog for captured monitoring data.
 */
export function showMonitoringPrivacySettings(): void {
    removeMonitoringModal();
    const overlay = document.createElement('div');
    overlay.id = 'monitoring-consent-modal';
    overlay.className = 'fixed inset-0 z-50 flex items-center justify-center bg-black/50 p-4';
    overlay.innerHTML = `
        <div class="bg-white dark:bg-gray-800 rounded-lg shadow-xl max-w-lg w-full p-6">
            <h3 class="text-lg font-semibold text-gray-800 dark:text-gray-100 mb-3">Privacy settings</h3>
            <p class="text-sm text-gray-600 dark:text-gray-300 mb-4">
                ${
                    _monitoringConsentGranted
                        ? 'You are currently sharing anonymized chat data.'
                        : 'You are not sharing chat data.'
                }
            </p>
            <div class="flex flex-col gap-2">
                <button data-action="delete"
                    class="px-4 py-2 rounded-lg bg-gray-200 dark:bg-gray-700 text-gray-800 dark:text-gray-100 text-left">
                    Delete my captured conversations
                </button>
                <button data-action="revoke"
                    class="px-4 py-2 rounded-lg bg-red-600 text-white text-left">
                    Stop sharing and delete my data
                </button>
                <button data-action="close"
                    class="px-4 py-2 rounded-lg bg-purple-600 text-white">
                    Close
                </button>
            </div>
        </div>
    `;
    document.body.appendChild(overlay);

    const finish = (message: string) => {
        overlay.innerHTML = `
            <div class="bg-white dark:bg-gray-800 rounded-lg shadow-xl max-w-lg w-full p-6">
                <p class="text-sm text-gray-700 dark:text-gray-200 mb-4">${message}</p>
                <button data-action="close" class="px-4 py-2 rounded-lg bg-purple-600 text-white">Close</button>
            </div>
        `;
        overlay.querySelector('[data-action="close"]')?.addEventListener('click', () => removeMonitoringModal());
    };

    overlay.querySelector('[data-action="close"]')?.addEventListener('click', () => removeMonitoringModal());
    overlay.querySelector('[data-action="delete"]')?.addEventListener('click', () => {
        void (async () => {
            try {
                const response = await fetch(`${API_BASE}/api/monitoring/forget`, {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ revoke: false }),
                });
                await parseJsonResponse(response);
                finish('Your captured conversations have been deleted.');
            } catch (error) {
                finish('Could not delete your data. Please try again.');
            }
        })();
    });
    overlay.querySelector('[data-action="revoke"]')?.addEventListener('click', () => {
        void (async () => {
            try {
                const response = await fetch(`${API_BASE}/api/monitoring/forget`, {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ revoke: true }),
                });
                await parseJsonResponse(response);
                _monitoringConsentGranted = false;
                storeMonitoringConsent({ granted: false, version: _monitoringConsentVersion });
                finish('Sharing stopped and your captured conversations have been deleted.');
            } catch (error) {
                finish('Could not update your privacy settings. Please try again.');
            }
        })();
    });
}

function recordMonitoringTurn(messageId: string, data: any): void {
    const monitoring = data?.monitoring;
    if (!monitoring || !monitoring.conversation_id) return;
    const element = document.getElementById(messageId);
    if (!element) return;
    element.dataset.conversationId = String(monitoring.conversation_id);
    element.dataset.turnIndex = String(monitoring.turn_index);
}


/**
 * Build HTML for the MCP tools hint bubble.
 */
export function buildMcpToolsHintHtml(): string {
    return `
        <div id="mcp-tools-hint" class="mcp-tools-hint bg-gradient-to-br from-purple-50 dark:from-purple-900/30 to-blue-50 dark:to-blue-900/30 border border-purple-200 dark:border-purple-700 rounded-lg p-4 shadow-sm max-w-2xl mx-auto">
            <div class="flex items-start gap-2 mb-3">
                <i class="fas fa-lightbulb text-purple-500 mt-0.5"></i>
                <p class="text-sm font-semibold text-gray-700 dark:text-gray-300">I can use specialized tools to help answer your questions. Try asking:</p>
            </div>
            <ul class="space-y-2 text-sm text-gray-600 dark:text-gray-400 ml-6">
                <li class="flex items-start gap-2">
                    <i class="fas fa-chart-pie text-purple-400 mt-0.5 flex-shrink-0"></i>
                    <span><em>"What are the main topics?"</em></span>
                </li>
                <li class="flex items-start gap-2">
                    <i class="fas fa-chart-line text-blue-400 mt-0.5 flex-shrink-0"></i>
                    <span><em>"How has the topic of large language models evolved over the years?"</em></span>
                </li>
                <li class="flex items-start gap-2">
                    <i class="fas fa-hexagon-nodes text-yellow-400 mt-0.5 flex-shrink-0"></i>
                    <span><em>"Show me a visual overview of how topics are clustered."</em></span>
                </li>
                <li class="flex items-start gap-2">
                    <i class="fas fa-search text-green-400 mt-0.5 flex-shrink-0"></i>
                    <span><em>"Find papers about reinforcement learning at ICLR"</em></span>
                </li>
                <li class="flex items-start gap-2">
                    <i class="fas fa-fire text-orange-400 mt-0.5 flex-shrink-0"></i>
                    <span><em>"How relevant is uncertainty quantification at NeurIPS?"</em></span>
                </li>
                <li class="flex items-start gap-2">
                    <i class="fas fa-info-circle text-indigo-400 mt-0.5 flex-shrink-0"></i>
                    <span><em>"Who are the authors of the paper titled 'Large Language Diffusion Models'?"</em></span>
                </li>
                <li class="flex items-start gap-2">
                    <i class="fas fa-star text-yellow-400 mt-0.5 flex-shrink-0"></i>
                    <span><em>"Give me a summary about the papers I marked as interesting!"</em></span>
                </li>
                <li class="flex items-start gap-2">
                    <i class="fas fa-wand-magic-sparkles text-pink-400 mt-0.5 flex-shrink-0"></i>
                    <span><em>"Based on my interesting papers, suggest other papers that may interest me."</em></span>
                </li>
                <li class="flex items-start gap-2">
                    <i class="fas fa-users text-teal-400 mt-0.5 flex-shrink-0"></i>
                    <span><em>"Who should I meet based on my interesting papers?"</em></span>
                </li>
                <li class="flex items-start gap-2">
                    <i class="fas fa-id-card text-cyan-400 mt-0.5 flex-shrink-0"></i>
                    <span><em>"Find papers that are interesting to me based on my ORCID record 0000-0002-2315-9247."</em></span>
                </li>
            </ul>
        </div>`;
}

/**
 * Remove the MCP tools hint bubble from the chat area (if present).
 */
export function removeMcpToolsHint(): void {
    const hint = document.getElementById('mcp-tools-hint');
    if (hint) {
        hint.classList.add('mcp-tools-hint-hide');
        let removed = false;
        const remove = () => {
            if (!removed) {
                removed = true;
                hint.remove();
            }
        };
        hint.addEventListener('animationend', remove, { once: true });
        setTimeout(remove, 500);
    }
}

/**
 * Insert the MCP tools hint bubble into the chat messages area.
 */
export function initMcpToolsHint(): void {
    const messagesDiv = document.getElementById('chat-messages');
    if (messagesDiv && !document.getElementById('mcp-tools-hint')) {
        messagesDiv.insertAdjacentHTML('beforeend', buildMcpToolsHintHtml());
    }
}

/**
 * Send chat message.
 */
export async function sendChatMessage(): Promise<void> {
    const input = document.getElementById('chat-input') as HTMLInputElement;
    const message = input.value.trim();

    if (!message) return;

    _chatGeneration += 1;

    if (!_hasUserSentMessage) {
        _hasUserSentMessage = true;
        removeMcpToolsHint();
    }

    setCurrentSearchTerm(message);

    addChatMessage(message, 'user');
    input.value = '';

    const loadingId = addChatMessage('Thinking...', 'assistant', true);

    try {
        const nPapers = parseInt((document.getElementById('n-papers') as HTMLSelectElement).value, 10);

        const chatSessionSelect = document.getElementById('chat-session-filter') as HTMLSelectElement;
        const sessions = Array.from(chatSessionSelect.selectedOptions).map(opt => opt.value);

        const selectedYears = getSelectedYears();
        const selectedConference = getSelectedConference();

        const requestBody: Record<string, any> = {
            message,
            n_papers: nPapers
        };

        const paperPriorities = getAllPaperPriorities();
        if (paperPriorities && Object.keys(paperPriorities).length > 0) {
            requestBody.paper_priorities = paperPriorities;
        }

        if (sessions.length > 0 && (sessions.length < chatSessionSelect.options.length || getSelectedLocation())) {
            requestBody.sessions = sessions;
        }

        if (selectedYears.length > 0) {
            requestBody.years = selectedYears;
        }

        if (selectedConference) {
            requestBody.conferences = [selectedConference];
        }

        if (_activeChatController) {
            _activeChatController.abort();
        }
        const controller = new AbortController();
        _activeChatController = controller;

        const response = await fetch(`${API_BASE}/api/chat`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify(requestBody),
            signal: controller.signal
        });

        if (!response.ok) {
            const data = await parseJsonResponse(response);
            if (data && data.error) {
                throw new Error(data.error);
            }
            throw new Error(`The request could not be completed (HTTP ${response.status}).`);
        }

        let accumulated = '';
        let finalData: any = null;
        let streamError: string | null = null;

        if (!response.body) {
            throw new Error('The server returned an empty chat stream.');
        }

        for await (const sse of parseSseStream(response.body)) {
            let payload: any = {};
            try {
                payload = sse.data ? JSON.parse(sse.data) : {};
            } catch (error) {
                console.warn('Ignoring malformed chat stream event', sse);
                continue;
            }

            if (sse.event === 'tool') {
                const phase = payload.phase === 'end' ? 'Thinking...' : `Using ${payload.name}...`;
                setStreamStatus(loadingId, phase);
            } else if (sse.event === 'token') {
                accumulated += payload.text || '';
                updateStreamingMessage(loadingId, accumulated);
            } else if (sse.event === 'final') {
                finalData = payload;
            } else if (sse.event === 'error') {
                streamError = payload.message || 'The chat request failed. Please try again.';
            }
        }

        if (_activeChatController === controller) {
            _activeChatController = null;
        }

        document.getElementById(loadingId)?.remove();

        if (streamError) {
            addChatMessage(streamError, 'assistant');
            return;
        }

        const data = finalData || { response: accumulated, papers: [], metadata: {}, visualizations: [] };

        if (data && data.error) {
            addChatMessage(data.error, 'assistant');
            return;
        }

        let responseText: string;
        let papers: Paper[];
        let metadata: ChatMetadata;
        let visualizations: Visualization[];
        if (typeof data.response === 'object' && data.response !== null) {
            responseText = data.response.response || JSON.stringify(data.response);
            papers = data.response.papers || [];
            metadata = data.response.metadata || {};
            visualizations = data.response.visualizations || [];
        } else if (typeof data.response === 'string') {
            responseText = data.response;
            papers = data.papers || [];
            metadata = data.metadata || {};
            visualizations = data.visualizations || [];
        } else {
            responseText = JSON.stringify(data.response);
            papers = [];
            metadata = {};
            visualizations = [];
        }

        if (!responseText && accumulated) {
            responseText = accumulated;
        }

        if (metadata.rewritten_query) {
            setCurrentSearchTerm(metadata.rewritten_query);
        }

        const lastAssistantMessageId = addChatMessage(responseText, 'assistant');
        recordMonitoringTurn(lastAssistantMessageId, data);

        if (visualizations.length > 0) {
            await ensurePlotly();
            renderChatVisualizations(visualizations);
        }

        displayChatPapers(papers, metadata);
    } catch (error) {
        document.getElementById(loadingId)?.remove();
        if (error && (error as Error).name === 'AbortError') {
            return;
        }
        console.error('Chat error:', error);
        const message = error && (error as Error).message
            ? `Sorry, I couldn't complete that request. ${(error as Error).message}`
            : "Sorry, I couldn't complete that request. Please try again.";
        addChatMessage(message, 'assistant');
    } finally {
        _activeChatController = null;
    }
}

/**
 * Update the streaming assistant message text.
 */
function updateStreamingMessage(messageId: string, text: string): void {
    const messageDiv = document.getElementById(messageId);
    if (!messageDiv) return;
    const content = messageDiv.querySelector('[data-chat-content]') as HTMLElement | null;
    if (content) {
        content.innerHTML = renderMarkdownWithLatex(text);
        const messagesDiv = document.getElementById('chat-messages');
        if (messagesDiv) messagesDiv.scrollTop = messagesDiv.scrollHeight;
    }
}

/**
 * Update the streaming status text while tools run.
 */
function setStreamStatus(messageId: string, text: string): void {
    const messageDiv = document.getElementById(messageId);
    if (!messageDiv) return;
    const content = messageDiv.querySelector('[data-chat-content]') as HTMLElement | null;
    if (content) {
        content.innerHTML = `<div class="markdown-content"><p>${escapeHtml(text)}</p></div>`;
    }
}

/**
 * Display chat papers in the side panel and mobile modal.
 */
export function displayChatPapers(papers: Paper[], metadata: ChatMetadata = {}): void {
    const papersDiv = document.getElementById('chat-papers');
    const modalContent = document.getElementById('papers-modal-content');
    const mobileBtnWrapper = document.getElementById('mobile-papers-btn-wrapper');
    const mobileCount = document.getElementById('mobile-papers-count');

    if (!papers || papers.length === 0) {
        const emptyHtml = renderEmptyState(
            'No papers found for this query',
            '',
            'fa-inbox'
        );
        if (papersDiv) papersDiv.innerHTML = emptyHtml;
        if (modalContent) modalContent.innerHTML = emptyHtml;
        if (mobileBtnWrapper) mobileBtnWrapper.classList.add('hidden');
        return;
    }

    let html = '';

    if (metadata.rewritten_query) {
        const wasRetrieved = metadata.retrieved_new_papers !== false;
        const cacheIcon = wasRetrieved ? 'fa-sync-alt' : 'fa-check-circle';
        const cacheColor = wasRetrieved ? 'text-blue-600' : 'text-green-600';
        const cacheText = wasRetrieved ? 'Retrieved new papers' : 'Using cached papers';

        html += `
            <div class="bg-gradient-to-r from-purple-50 to-blue-50 dark:from-purple-900/20 dark:to-blue-900/20 border border-purple-200 dark:border-purple-700 rounded-lg p-4 mb-4 shadow-sm">
                <div class="flex items-start gap-2 mb-2">
                    <i class="fas fa-magic text-purple-600 mt-1"></i>
                    <div class="flex-1">
                        <h3 class="text-sm font-semibold text-gray-700 dark:text-gray-300 mb-1">Optimized Search Query</h3>
                        <p class="text-sm text-gray-800 dark:text-gray-200 font-medium italic">"${escapeHtml(metadata.rewritten_query)}"</p>
                    </div>
                </div>
                <div class="flex items-center gap-2 text-xs text-gray-600 dark:text-gray-400 mt-2 pt-2 border-t border-purple-200 dark:border-purple-700">
                    <i class="fas ${cacheIcon} ${cacheColor}"></i>
                    <span>${cacheText}</span>
                    <span class="ml-auto">${papers.length} paper${papers.length !== 1 ? 's' : ''} found</span>
                </div>
            </div>
        `;
    }

    papers.forEach((paper, index) => {
        const citationNumber = typeof paper.citation_number === 'number' ? paper.citation_number : index + 1;
        html += formatPaperCard(paper, {
            compact: true,
            showNumber: citationNumber,
            idPrefix: `paper-${citationNumber}`
        });
    });

    if (papersDiv) papersDiv.innerHTML = html;
    if (modalContent) modalContent.innerHTML = html;

    if (mobileBtnWrapper) {
        mobileBtnWrapper.classList.remove('hidden');
        if (mobileCount) mobileCount.textContent = String(papers.length);
    }
}

/**
 * Add chat message to conversation.
 *
 * @returns Message ID
 */
export function addChatMessage(text: string, role: string, isLoading = false): string {
    const messagesDiv = document.getElementById('chat-messages') as HTMLElement;
    const messageId = `msg-${++_messageIdCounter}`;

    const isUser = role === 'user';
    const bgColor = isUser ? 'bg-purple-600 text-white' : 'bg-white dark:bg-gray-800 text-gray-700 dark:text-gray-200';
    const iconBg = isUser ? 'bg-gray-600' : 'bg-purple-600';
    const icon = isUser ? 'fa-user' : 'fa-robot';
    const justifyClass = isUser ? 'justify-end' : 'justify-start';

    const contentHtml = isUser
        ? `<p class="whitespace-pre-wrap">${escapeHtml(text)}</p>`
        : `<div class="markdown-content">${renderMarkdownWithLatex(text)}</div>`;

    const messageDiv = document.createElement('div');
    messageDiv.id = messageId;
    messageDiv.className = 'chat-message';
    messageDiv.dataset.role = role;
    messageDiv.innerHTML = `
        <div class="flex items-start gap-3 ${justifyClass}">
            ${!isUser ? `
                <div class="flex-shrink-0 w-8 h-8 ${iconBg} rounded-full flex items-center justify-center text-white">
                    <i class="fas ${icon} text-sm"></i>
                </div>
            ` : ''}
            <div class="${bgColor} rounded-lg p-4 shadow-sm max-w-2xl">
                <div data-chat-content>${contentHtml}</div>
                ${isLoading ? '<div class="spinner mt-2" style="width: 20px; height: 20px; border-width: 2px;"></div>' : ''}
                ${!isUser && !isLoading && !window.readOnly ? `
                <div class="chat-feedback-buttons flex items-center gap-2 mt-3 pt-2 border-t border-gray-100 dark:border-gray-600">
                    <span class="text-s text-gray-500 dark:text-gray-400 mr-1">Helpful?</span>
                    <button class="chat-feedback-btn text-gray-400 hover:text-green-600 transition-colors p-1"
                        data-rating="up" data-msg-id="${messageId}" title="Thumbs up">
                        <i class="fas fa-thumbs-up text-s"></i>
                    </button>
                    <button class="chat-feedback-btn text-gray-400 hover:text-red-600 transition-colors p-1"
                        data-rating="down" data-msg-id="${messageId}" title="Thumbs down">
                        <i class="fas fa-thumbs-down text-s"></i>
                    </button>
                </div>
                ` : ''}
            </div>
            ${isUser ? `
                <div class="flex-shrink-0 w-8 h-8 ${iconBg} rounded-full flex items-center justify-center text-white">
                    <i class="fas ${icon} text-sm"></i>
                </div>
            ` : ''}
        </div>
    `;

    if (!isUser && !isLoading) {
        const feedbackBtns = messageDiv.querySelectorAll('.chat-feedback-btn');
        feedbackBtns.forEach(btn => {
            btn.addEventListener('click', () => {
                const el = btn as HTMLElement;
                handleChatFeedback(el.dataset.msgId as string, el.dataset.rating as string);
            });
        });
    }

    messagesDiv.appendChild(messageDiv);
    messagesDiv.scrollTop = messagesDiv.scrollHeight;

    if (!isUser && !isLoading && !_feedbackHighlightShown) {
        _feedbackHighlightShown = true;
        const feedbackDiv = messageDiv.querySelector('.chat-feedback-buttons');
        if (feedbackDiv) {
            feedbackDiv.classList.add('feedback-highlight');
            const buttons = feedbackDiv.querySelectorAll('.chat-feedback-btn');
            buttons.forEach((btn, index) => {
                (btn as HTMLElement).style.animationDelay = `${index * 0.15 + 0.5}s`;
                btn.classList.add('feedback-bounce');
            });
        }
    }

    return messageId;
}

/**
 * Reset chat conversation.
 */
export async function resetChat(): Promise<void> {
    const generationAtStart = _chatGeneration;
    const input = document.getElementById('chat-input') as HTMLInputElement | null;
    const sendButton = document.querySelector<HTMLButtonElement>("button[onclick*='sendChatMessage']");
    if (input) input.disabled = true;
    if (sendButton) sendButton.disabled = true;

    if (_activeChatController) {
        _activeChatController.abort();
        _activeChatController = null;
    }
    try {
        const response = await fetch(`${API_BASE}/api/chat/reset`, {
            method: 'POST'
        });
        if (!response.ok) {
            throw new Error(`Reset failed (HTTP ${response.status})`);
        }

        // A message sent while the reset request was in flight owns the thread;
        // do not wipe it with the reset confirmation.
        if (_chatGeneration !== generationAtStart) {
            return;
        }

        const messagesDiv = document.getElementById('chat-messages') as HTMLElement;
        messagesDiv.innerHTML = '';
        const conf = getSelectedConference() || 'conference';
        addChatMessage(`Conversation reset. How can I help you explore ${conf} abstracts?`, 'assistant');

        _hasUserSentMessage = false;
        initMcpToolsHint();

        const emptyHtml = renderEmptyState(
            'Ask a question to see relevant papers',
            '',
            'fa-inbox'
        );
        const papersDiv = document.getElementById('chat-papers');
        if (papersDiv) papersDiv.innerHTML = emptyHtml;
        const modalContent = document.getElementById('papers-modal-content');
        if (modalContent) modalContent.innerHTML = emptyHtml;

        const mobileBtnWrapper = document.getElementById('mobile-papers-btn-wrapper');
        if (mobileBtnWrapper) mobileBtnWrapper.classList.add('hidden');
    } catch (error) {
        console.error('Error resetting chat:', error);
    } finally {
        if (input) input.disabled = false;
        if (sendButton) sendButton.disabled = false;
    }
}

/**
 * Render visualizations returned by MCP tools in the chat area.
 */
export function renderChatVisualizations(visualizations: Visualization[]): void {
    const messagesDiv = document.getElementById('chat-messages') as HTMLElement;

    for (let i = 0; i < visualizations.length; i++) {
        const viz = visualizations[i];
        const wrapper = document.createElement('div');
        wrapper.className = 'chat-message';

        const plotId = `chat-plot-${Date.now()}-${i}-${Math.random().toString(36).slice(2, 7)}`;

        wrapper.innerHTML = `
            <div class="flex items-start gap-3 justify-start">
                <div class="flex-shrink-0 w-8 h-8 bg-purple-600 rounded-full flex items-center justify-center text-white">
                    <i class="fas fa-chart-line text-sm"></i>
                </div>
                <div class="bg-white dark:bg-gray-800 rounded-lg p-4 shadow-sm w-full max-w-2xl">
                    <div id="${plotId}" style="width:100%;height:400px;"></div>
                    <div id="${plotId}-legend" class="mt-2 flex flex-wrap items-center justify-center gap-x-4 gap-y-1 text-xs text-gray-600 dark:text-gray-300 hidden"></div>
                </div>
            </div>
        `;

        messagesDiv.appendChild(wrapper);

        if (viz.type === 'topic_evolution') {
            _renderTopicEvolutionChart(plotId, viz);
        } else if (viz.type === 'cluster_visualization') {
            _renderClusterVisualizationChart(plotId, viz);
        }
    }

    messagesDiv.scrollTop = messagesDiv.scrollHeight;
}

/**
 * Color palette for multi-conference line plots.
 */
const CONFERENCE_COLORS = ['#7c3aed', '#2563eb', '#059669', '#d97706', '#dc2626', '#6366f1', '#0891b2', '#be185d'];

/**
 * Render a topic evolution line chart using Plotly.
 */
function _renderTopicEvolutionChart(plotId: string, viz: Visualization): void {
    const topics = viz.topics || [];
    const topicConferenceData = viz.conference_data || {};

    const traces: any[] = [];
    let colorIdx = 0;
    const allConferences = new Set<string>();

    for (const topicName of topics) {
        const conferenceData = topicConferenceData[topicName] || {};
        const conferences = Object.keys(conferenceData);
        conferences.forEach(c => allConferences.add(c));

        for (const conf of conferences) {
            const cdata = conferenceData[conf] || {};
            const yearRelative = cdata.year_relative || {};
            const years = Object.keys(yearRelative).sort();
            const values = years.map(y => yearRelative[y]);

            let name: string;
            if (topics.length > 1 && allConferences.size > 1) {
                name = `${topicName} (${conf})`;
            } else if (topics.length > 1) {
                name = topicName;
            } else {
                name = conf;
            }

            traces.push({
                x: years.map(Number),
                y: values,
                type: 'scatter',
                mode: 'lines+markers',
                name: name,
                line: { color: CONFERENCE_COLORS[colorIdx % CONFERENCE_COLORS.length], width: 2 },
                marker: { size: 6 }
            });
            colorIdx++;
        }
    }

    if (traces.length === 0) return;

    const uniqueConfs = [...allConferences];
    const confLabel = uniqueConfs.length === 1
        ? ` (${uniqueConfs[0]})`
        : uniqueConfs.length > 1
            ? ` (${uniqueConfs.join(', ')})`
            : '';
    const topicLabel = topics.length === 1
        ? topics[0]
        : topics.join(', ');

    const isDark = window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches;
    const fontColor = isDark ? '#e5e7eb' : '#374151';

    const layout = {
        title: { text: `Topic Evolution: ${topicLabel}${confLabel}` },
        xaxis: { title: { text: 'Year' }, type: 'linear', automargin: true, dtick: 1, showgrid: false, zeroline: false },
        yaxis: { title: { text: 'Percentage of Papers (%)' }, automargin: true, showgrid: false, zeroline: false },
        margin: { t: 50, b: 60, l: 80, r: 20 },
        paper_bgcolor: 'rgba(0,0,0,0)',
        plot_bgcolor: 'rgba(0,0,0,0)',
        font: { color: fontColor },
        showlegend: false
    };

    if (typeof Plotly !== 'undefined') {
        Plotly.newPlot(plotId, traces, layout, { responsive: true, displayModeBar: false });
    }

    renderTraceLegend(document.getElementById(`${plotId}-legend`), traces, (index, isVisible) => {
        if (typeof Plotly === 'undefined') return;
        Plotly.restyle(plotId, { visible: isVisible ? true : 'legendonly' }, [index]);
    });
}

/**
 * Render a cluster visualization scatter plot using Plotly.
 */
function _renderClusterVisualizationChart(plotId: string, viz: Visualization): void {
    const points = viz.points || [];
    if (points.length === 0) return;

    const clusters: Record<string, { x: number[]; y: number[]; text: string[] }> = {};
    for (const p of points) {
        let cid: number | string = 0;
        if (p.cluster !== undefined) {
            cid = p.cluster;
        } else if (p.cluster_id !== undefined) {
            cid = p.cluster_id;
        }
        if (!clusters[cid]) clusters[cid] = { x: [], y: [], text: [] };
        clusters[cid].x.push(p.x);
        clusters[cid].y.push(p.y);
        clusters[cid].text.push(p.title || '');
    }

    const centers = viz.cluster_centers || {};
    const labels = viz.cluster_labels || {};
    const descriptions = viz.cluster_descriptions || {};

    const clusterIds = Object.keys(clusters);
    const colorById: Record<string, string> = {};
    clusterIds.forEach((cid, index) => {
        colorById[cid] = PLOTLY_COLORS[index % PLOTLY_COLORS.length];
    });

    const traces: any[] = clusterIds.map(cid => ({
        x: clusters[cid].x,
        y: clusters[cid].y,
        text: clusters[cid].text,
        mode: 'markers',
        type: 'scatter',
        name: `Cluster ${cid}`,
        marker: { size: 4, opacity: 0.7, color: colorById[cid] },
        hovertemplate: `%{text}<extra>Cluster ${cid}</extra>`
    }));

    const starX: number[] = [];
    const starY: number[] = [];
    const starText: string[] = [];
    const starCustomdata: Array<{ size: number; description: string }> = [];
    const starColors: string[] = [];

    clusterIds.forEach(cid => {
        const numericId = Number(cid);
        if (!Number.isNaN(numericId) && numericId < 0) return;

        const clusterPoints = clusters[cid];
        const label = labels[cid] || `Cluster ${cid}`;
        const description = descriptions[cid] || '';
        const center = centers[cid];
        const resolvedCenter = center || {
            x: clusterPoints.x.reduce((sum, value) => sum + value, 0) / clusterPoints.x.length,
            y: clusterPoints.y.reduce((sum, value) => sum + value, 0) / clusterPoints.y.length
        };

        starX.push(resolvedCenter.x);
        starY.push(resolvedCenter.y);
        starText.push(label);
        starColors.push(colorById[cid]);
        starCustomdata.push({ size: clusterPoints.x.length, description });
    });

    if (starX.length > 0) {
        const hasDescriptions = starCustomdata.some(item => Boolean(item.description));
        const starHoverTemplate = hasDescriptions
            ? '<b>%{text}</b><br>' +
              '%{customdata.description}<br>' +
              '%{customdata.size} papers<br>' +
              '<extra></extra>'
            : '<b>%{text}</b><br>' +
              '%{customdata.size} papers<br>' +
              '<extra></extra>';

        traces.push({
            x: starX,
            y: starY,
            text: starText,
            customdata: starCustomdata,
            mode: 'markers',
            type: 'scatter',
            name: 'Clusters',
            marker: {
                size: 16,
                opacity: 1.0,
                symbol: 'star',
                color: starColors,
                line: { color: 'white', width: 2 }
            },
            hovertemplate: starHoverTemplate,
            showlegend: false
        });
    }

    const stats = viz.statistics || {};
    const title = `Cluster Visualization (${stats.total_papers || points.length} papers, ${stats.n_clusters || Object.keys(clusters).length} clusters)`;

    const isDark = window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches;
    const fontColor = isDark ? '#e5e7eb' : '#374151';

    const layout = {
        title: title,
        xaxis: { title: '', zeroline: false, showticklabels: false, showgrid: false },
        yaxis: { title: '', zeroline: false, showticklabels: false, showgrid: false },
        margin: { t: 40, b: 20, l: 20, r: 20 },
        showlegend: false,
        paper_bgcolor: 'rgba(0,0,0,0)',
        plot_bgcolor: 'rgba(0,0,0,0)',
        font: { color: fontColor },
        hovermode: 'closest'
    };

    if (typeof Plotly !== 'undefined') {
        Plotly.newPlot(plotId, traces, layout, { responsive: true, displayModeBar: false });
    }
}

/**
 * Collect the current chat transcript from the DOM.
 */
function collectChatTranscript(): Array<{ role: string; text: string }> {
    const messagesDiv = document.getElementById('chat-messages');
    if (!messagesDiv) return [];

    const messages: Array<{ role: string; text: string }> = [];
    const messageDivs = messagesDiv.querySelectorAll('.chat-message[data-role]');

    for (const msgDiv of messageDivs) {
        const role = (msgDiv as HTMLElement).dataset.role;
        const contentEl = msgDiv.querySelector('[data-chat-content]');

        if (contentEl) {
            messages.push({
                role: role as string,
                text: contentEl.textContent!.trim()
            });
        }
    }

    return messages;
}

/**
 * Handle chat feedback (thumbs up/down) button click.
 *
 * The rating is attached to the already-stored assistant message when the
 * user consented to monitoring data collection.  Without consent the click is
 * purely visual.
 */
export async function handleChatFeedback(messageId: string, rating: string): Promise<void> {
    if (window.readOnly) {
        return;
    }

    const messageDiv = document.getElementById(messageId);
    const conversationId = messageDiv?.dataset.conversationId;
    const turnIndex = messageDiv?.dataset.turnIndex;

    if (messageDiv) {
        const feedbackDiv = messageDiv.querySelector('.chat-feedback-buttons');
        if (feedbackDiv) {
            const buttons = feedbackDiv.querySelectorAll('.chat-feedback-btn');
            buttons.forEach(btn => { (btn as HTMLButtonElement).disabled = true; });

            const selectedBtn = feedbackDiv.querySelector(`[data-rating="${rating}"]`);
            if (selectedBtn) {
                selectedBtn.classList.remove('text-gray-400');
                selectedBtn.classList.add(rating === 'up' ? 'text-green-600' : 'text-red-600');
            }
        }
    }

    if (!_monitoringConsentGranted || !conversationId || turnIndex === undefined) {
        if (messageDiv) {
            const feedbackDiv = messageDiv.querySelector('.chat-feedback-buttons');
            if (feedbackDiv) {
                feedbackDiv.innerHTML = '<span class="text-s text-gray-500">Thanks for your feedback!</span>';
            }
        }
        return;
    }

    try {
        const response = await fetch(`${API_BASE}/api/monitoring/rating`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({
                rating,
                conversation_id: conversationId,
                turn_index: Number(turnIndex),
            }),
        });
        await parseJsonResponse(response);

        if (messageDiv) {
            const feedbackDiv = messageDiv.querySelector('.chat-feedback-buttons');
            if (feedbackDiv) {
                feedbackDiv.innerHTML = '<span class="text-s text-gray-500">Thanks for your feedback!</span>';
            }
        }
    } catch (error) {
        console.error('Error sending chat feedback:', error);
        if (messageDiv) {
            const feedbackDiv = messageDiv.querySelector('.chat-feedback-buttons');
            if (feedbackDiv) {
                const buttons = feedbackDiv.querySelectorAll('.chat-feedback-btn');
                buttons.forEach(btn => { (btn as HTMLButtonElement).disabled = false; });
                const errorSpan = document.createElement('span');
                errorSpan.className = 'text-s text-red-500';
                errorSpan.textContent = (error as Error).message || 'Could not send feedback. Please try again.';
                feedbackDiv.appendChild(errorSpan);
            }
        }
    }
}

/**
 * Open the relevant papers modal (used on narrow screens).
 */
export function openPapersModal(): void {
    const modal = document.getElementById('papers-modal');
    if (modal) {
        modal.classList.remove('hidden');
        modal.classList.add('flex');
    }
}

/**
 * Close the relevant papers modal.
 */
export function closePapersModal(): void {
    const modal = document.getElementById('papers-modal');
    if (modal) {
        modal.classList.add('hidden');
        modal.classList.remove('flex');
    }
}

/**
 * Reset internal module state. Intended for use in tests only.
 */
export function _resetChatState(): void {
    _hasUserSentMessage = false;
    _chatGeneration = 0;
    _feedbackHighlightShown = false;
    _messageIdCounter = 0;
    _monitoringEnabled = false;
    _monitoringConsentGranted = false;
    _monitoringConsentVersion = '';
    removeMonitoringModal();
}

/**
 * Re-apply font colour to every active Plotly chart inside the chat message area.
 */
function _refreshChatPlotColors(): void {
    const isDark = window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches;
    const fontColor = isDark ? '#e5e7eb' : '#374151';
    const messagesDiv = document.getElementById('chat-messages');
    if (!messagesDiv || typeof Plotly === 'undefined') return;
    messagesDiv.querySelectorAll('.js-plotly-plot').forEach(function (el) {
        Plotly.relayout(el, { 'font.color': fontColor });
    });
}

if (typeof window !== 'undefined' && window.matchMedia) {
    window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', _refreshChatPlotColors);
}
