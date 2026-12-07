
/*
 * ============================================================
 * Heal-SPACE — Evaluation Session Recorder
 * ============================================================
 *
 * Records browser conversations for evaluation.
 *
 * Supports:
 * - Session creation
 * - Character, background, and diagnosis
 * - Text and voice conversations
 * - Vector RAG retrieval context
 * - Full Qdrant source metadata
 * - Session completion
 *
 * Flask endpoints:
 * POST /evaluation/start
 * POST /evaluation/turn
 * POST /evaluation/finish
 *
 * Development/testing use with fictional scenarios only.
 */

window.HealEval = (() => {

    // ========================================================
    // STATE
    // ========================================================

    let sessionId = null;

    // Ensures requests are processed in their original order.
    // Important: start must finish before turns are recorded,
    // and all turns must finish before the session ends.
    let queue = Promise.resolve();

    let sessionFinished = false;


    // ========================================================
    // SEND REQUEST TO FLASK
    // ========================================================

    async function send(path, payload) {

        const response = await fetch(`/evaluation/${path}`, {
            method: "POST",

            headers: {
                "Content-Type": "application/json",
            },

            body: JSON.stringify({
                session_id: sessionId,
                ...payload,
            }),
        });

        if (!response.ok) {

            const errorText = await response.text();

            throw new Error(
                `Evaluation ${path} failed ` +
                `(${response.status}): ${errorText}`
            );
        }

        return await response.json();
    }


    // ========================================================
    // REQUEST QUEUE
    // ========================================================

    function enqueue(path, payload) {

        // Wait for the previous operation before sending.
        const task = queue.then(() => {
            return send(path, payload);
        });

        // Keep the queue operational even if an individual
        // request fails. Return the original task so its
        // caller can still detect the error.
        queue = task.catch((error) => {

            console.error(
                `[HealEval] ${path} request failed:`,
                error
            );

        });

        return task;
    }


    // ========================================================
    // START EVALUATION SESSION
    // ========================================================

    function start({
        character,
        background,
        diagnosis = "",
    }) {

        if (sessionId && !sessionFinished) {
            return Promise.resolve({
                ok: true,
                session_id: sessionId,
            });
        }

        // Create a unique ID for this browser session.
        sessionId = crypto.randomUUID();

        sessionFinished = false;

        // Store only the session identifier here.
        // The full session data is saved by Flask.
        sessionStorage.setItem(
            "evaluationSessionId",
            sessionId
        );

        console.log(
            "[HealEval] Starting evaluation session:",
            sessionId
        );

        return enqueue("start", {
            character: character,
            background: background,
            diagnosis: diagnosis,
        });
    }


    // ========================================================
    // RECORD A COMPLETED CONVERSATION EXCHANGE
    // ========================================================

    function recordTurn(
        user,
        assistant,
        retrievalContext = [],
        retrievalSources = [],
        chatModel = null
    ) {

        if (!sessionId) {

            console.warn(
                "[HealEval] Cannot record turn: " +
                "no active evaluation session."
            );

            return Promise.resolve(null);
        }

        if (sessionFinished) {

            console.warn(
                "[HealEval] Cannot record turn: " +
                "session already finished."
            );

            return Promise.resolve(null);
        }

        // Avoid saving incomplete or empty responses.
        if (
            typeof user !== "string" ||
            typeof assistant !== "string" ||
            !user.trim() ||
            !assistant.trim()
        ) {
            return Promise.resolve(null);
        }

        // Retrieved text actually provided to Qwen.
        const context = Array.isArray(retrievalContext)
            ? retrievalContext.filter(
                item => typeof item === "string"
            )
            : [];

        // Full retrieved PDF metadata.
        const sources = Array.isArray(retrievalSources)
            ? retrievalSources.filter(
                item => item && typeof item === "object"
            )
            : [];

        console.log(
            "[HealEval] Recording exchange:",
            {
                context_passages: context.length,
                retrieval_sources: sources.length,
            }
        );

        return enqueue("turn", {
            turn_id: crypto.randomUUID(),
            user: user,
            assistant: assistant,
            retrieval_context: context,
            retrieval_sources: sources,
            chat_model: chatModel,
        });
    }


    // ========================================================
    // FINISH EVALUATION SESSION
    // ========================================================

    async function finish() {

        if (!sessionId) {
            throw new Error(
                "No active evaluation session exists."
            );
        }

        if (sessionFinished) {
            return {
                ok: true,
                session_id: sessionId,
                already_finished: true,
            };
        }

        console.log(
            "[HealEval] Finishing session:",
            sessionId
        );

        // Finish is queued after all previously
        // recorded exchanges.
        const result = await enqueue("finish", {});

        sessionFinished = true;

        console.log(
            "[HealEval] Session saved:",
            result
        );

        return result;
    }


    // ========================================================
    // PUBLIC API
    // ========================================================

    return {
        start,
        recordTurn,
        finish,
    };

})();
