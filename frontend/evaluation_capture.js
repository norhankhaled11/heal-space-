
/*
 * Heal-SPACE evaluation session recorder.
 * Development use with fictional scenarios only.
 */

window.HealEval = (() => {
    let sessionId = null;
    let queue = Promise.resolve();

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
            throw new Error(
                `${path}: ${response.status} ${await response.text()}`
            );
        }

        return response.json();
    }

    function enqueue(path, payload) {
        const task = queue.then(() => send(path, payload));

        queue = task.catch((error) => {
            console.error("Evaluation capture failed:", error);
        });

        return task;
    }

    return {
        start({ character, background, diagnosis }) {
            sessionId = crypto.randomUUID();

            sessionStorage.setItem(
                "evaluationSessionId",
                sessionId
            );

            return enqueue("start", {
                character,
                background,
                diagnosis,
            });
        },

        recordTurn(user, assistant, retrievalContext = []) {
            if (
                !sessionId ||
                !user?.trim() ||
                !assistant?.trim()
            ) {
                return Promise.resolve();
            }

            return enqueue("turn", {
                user,
                assistant,
                retrieval_context: Array.isArray(retrievalContext)
                    ? retrievalContext
                    : [],
            });
        },

        finish() {
            if (!sessionId) return Promise.resolve();

            return enqueue("finish", {});
        },
    };
})();
