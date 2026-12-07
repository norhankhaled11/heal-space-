
// ========================================
// HEAL-SPACE — FLASK CHAT API
// ========================================

async function requestReply(
    userText,
    {
        bubble = null,
        controller = new AbortController(),
        commitHistory = true,
        lockInput = true,
        playAudio = true,
    } = {}
) {
    if (evaluationFinished) return null;
    if (lockInput && requestInProgress) return null;

    if (lockInput) {
        requestInProgress = true;
        disableChat();
    }

    activeRequestController = controller;

    const thinkingBubble =
        bubble || addMessage("...", "bot");

    const answerBubble =
        thinkingBubble.querySelector(".bubble");

    let answer = "";
    let completion = {};
    let streamCompleted = false;

    try {
        if (window.location.protocol === "file:") {
            throw new Error(
                "Start Flask and open http://localhost:5000/chat.html."
            );
        }

        // ====================================
        // SEND REQUEST TO FLASK
        // ====================================

        const response = await fetch("/chat", {
            method: "POST",
            signal: controller.signal,

            headers: {
                "Content-Type": "application/json",
            },

            body: JSON.stringify({
                message: userText,
                history: conversationHistory,
                background: background,
                diagnosis: diagnosis,
                role_to_play: roleToPlay,
            }),
        });

        if (!response.ok) {
            const body = await response.text();
            let detail = body || response.statusText;

            if (
                response.headers.get("content-type")
                    ?.includes("application/json")
            ) {
                try {
                    detail = JSON.parse(body).error || detail;
                } catch {
                    // Preserve the original error text.
                }
            }

            throw new Error(
                `Chat request failed (${response.status}): ${detail}`
            );
        }

        if (!response.body) {
            throw new Error("Response stream unavailable.");
        }

        // ====================================
        // READ NDJSON STREAM
        // ====================================

        const reader = response.body.getReader();
        const decoder = new TextDecoder();

        let pending = "";

        function handleEvent(line) {
            if (!line.trim()) return;

            const event = JSON.parse(line);

            if (event.type === "chunk") {
                answer += event.text || "";

                answerBubble.textContent = answer;
                scrollToBottom();

            } else if (event.type === "error") {
                throw new Error(
                    event.error || "Generation failed."
                );

            } else if (event.type === "done") {
                completion = event;
                streamCompleted = true;
            }
        }

        while (true) {
            const { value, done } = await reader.read();

            pending += decoder.decode(
                value || new Uint8Array(),
                { stream: !done }
            );

            const lines = pending.split("\n");
            pending = lines.pop();

            for (const line of lines) {
                handleEvent(line);
            }

            if (done) break;
        }

        handleEvent(pending);

        if (!streamCompleted) {
            throw new Error(
                "Chat stream ended before completion."
            );
        }

        // ====================================
        // CLEAN THE FINAL RESPONSE
        // ====================================

        answer = cleanDialogue(completion.text ?? answer);
        answerBubble.textContent = answer;

        const retrievalContext = Array.isArray(
            completion.retrieval_context
        ) ? completion.retrieval_context : [];

        const retrievalSources = Array.isArray(
            completion.retrieval_sources
        ) ? completion.retrieval_sources : [];
        const chatModel = completion.chat_model ?? null;

        // ====================================
        // SAVE COMPLETED TEXT EXCHANGE
        // ====================================

        if (commitHistory) {
            if (userText) {
                conversationHistory.push({
                    role: "user",
                    content: userText,
                });
            }

            conversationHistory.push({
                role: "assistant",
                content: answer,
            });

            if (userText && answer) {
                void window.HealEval.recordTurn(
                    userText,
                    answer,
                    retrievalContext,
                    retrievalSources,
                    chatModel
                );
            }
        }

        // ====================================
        // AUDIO PLAYBACK
        // ====================================

        if (playAudio && completion.audio_url) {
            playReplyAudio(completion.audio_url);
        }

        return {
            answer,
            audioUrl: completion.audio_url || null,
            retrievalContext,
            retrievalSources,
            chatModel,
        };

    } catch (error) {
        if (controller.signal.aborted) {
            if (!commitHistory) {
                thinkingBubble.remove();
            }
            return null;
        }

        console.error("Chat API failed:", error);

        answerBubble.textContent =
            `Something went wrong: ${error.message}`;

        return null;

    } finally {
        if (activeRequestController === controller) {
            activeRequestController = null;
        }

        if (lockInput) {
            requestInProgress = false;

            if (!evaluationFinished) {
                input.disabled = false;
                sendButton.disabled = false;
                micButton.disabled = false;
                input.focus();
            }
        }

        scrollToBottom();
    }
}
