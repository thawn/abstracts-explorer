/**
 * API Utility Functions
 *
 * This module provides utility functions for API calls.
 */

const TIMEOUT_MESSAGE =
    'The server took too long to respond. Please try again. ' +
    'If this keeps happening, try a narrower request or fewer papers.';
const UNAVAILABLE_MESSAGE =
    'The server is temporarily unavailable. Please try again  later.';

/**
 * Error thrown for a failed API response.
 *
 * The error message remains in ``message`` so existing callers keep working;
 * the stable machine-readable ``code`` and HTTP ``status`` are additive.
 */
export class ApiRequestError extends Error {
    code?: string;
    status: number;

    constructor(message: string, status: number, code?: string) {
        super(message);
        this.name = 'ApiRequestError';
        this.status = status;
        this.code = code;
    }
}

/**
 * Parse a fetch response as JSON with helpful handling for non-JSON bodies.
 *
 * Reverse proxies may return an HTML error page (for example a 504 gateway
 * timeout) instead of the JSON produced by the application.  Calling
 * ``response.json()`` directly then throws a cryptic ``SyntaxError``.  This
 * helper converts that case into an actionable error message.
 *
 * @param response - Fetch response
 * @returns Parsed JSON body
 */
export async function parseJsonResponse(response: Response): Promise<any> {
    let data: any;
    try {
        data = await response.json();
    } catch (error) {
        if (response.status === 504 || response.status === 502) {
            throw new Error(TIMEOUT_MESSAGE);
        }
        if (response.status === 503) {
            throw new Error(UNAVAILABLE_MESSAGE);
        }
        throw new Error('The server returned an unexpected response. Please try again.');
    }

    if (response.ok === false) {
        if (data && data.error) {
            throw new ApiRequestError(data.error, response.status, data.code);
        }
        if (response.status === 504 || response.status === 502) {
            throw new ApiRequestError(TIMEOUT_MESSAGE, response.status);
        }
        if (response.status === 503) {
            throw new ApiRequestError(UNAVAILABLE_MESSAGE, response.status);
        }
        throw new ApiRequestError(
            `The request could not be completed (HTTP ${response.status}). Please try again.`,
            response.status
        );
    }

    return data;
}
