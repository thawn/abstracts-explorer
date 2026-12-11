/**
 * Plot-related UI helpers.
 */

import { escapeAttr, escapeHtml } from './dom-utils.js';

export interface LegendTrace {
    name?: string;
    line?: { color?: string };
    visible?: boolean | 'legendonly';
}

/**
 * Return whether a Plotly trace is hidden from the legend.
 *
 * @param trace - Trace to inspect
 * @returns True when the trace is not visible
 */
function isTraceHidden(trace: LegendTrace): boolean {
    return trace.visible === 'legendonly' || trace.visible === false;
}

/**
 * Update an item's visual and accessible state.
 *
 * @param button - Legend item button
 * @param hidden - Whether the trace is hidden
 */
function updateItemState(button: HTMLButtonElement, hidden: boolean): void {
    button.setAttribute('aria-pressed', String(!hidden));
    button.classList.toggle('opacity-40', hidden);
}

/**
 * Render a flexible HTML legend for Plotly traces below a chart.
 *
 * The legend wraps naturally so its container can grow without shrinking the
 * fixed-height Plotly plot. Items are clickable and toggle trace visibility
 * through the optional callback.
 *
 * @param container - Legend container element
 * @param traces - Traces to render
 * @param onToggle - Called with the trace index and new visibility state
 */
export function renderTraceLegend(
    container: HTMLElement | null,
    traces: LegendTrace[],
    onToggle?: (index: number, isVisible: boolean) => void
): void {
    if (!container) return;

    if (!traces || traces.length <= 1) {
        container.innerHTML = '';
        container.classList.add('hidden');
        return;
    }

    container.classList.remove('hidden');
    container.innerHTML = traces.map((trace, index) => {
        const name = escapeHtml(trace.name || '');
        const color = escapeAttr(trace.line?.color || '#6b7280');
        const hidden = isTraceHidden(trace);
        return `<button type="button" data-trace-index="${index}" aria-pressed="${!hidden}" class="inline-flex items-center gap-1.5 whitespace-nowrap rounded px-1 py-0.5 transition-opacity hover:bg-gray-100 dark:hover:bg-gray-700${hidden ? ' opacity-40' : ''}"><span aria-hidden="true" style="display:inline-block;width:16px;height:2px;border-radius:9999px;background-color:${color};"></span><span>${name}</span></button>`;
    }).join('');

    container.querySelectorAll<HTMLButtonElement>('button[data-trace-index]').forEach((button) => {
        const index = Number(button.dataset.traceIndex);
        button.addEventListener('click', () => {
            const trace = traces[index];
            if (!trace) return;

            const wasHidden = isTraceHidden(trace);
            trace.visible = wasHidden ? true : 'legendonly';
            const nowHidden = !wasHidden;
            updateItemState(button, nowHidden);
            if (onToggle) {
                onToggle(index, !nowHidden);
            }
        });
    });
}
