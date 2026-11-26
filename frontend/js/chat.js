
// ========================================
// HEAL-SPACE — CHAT INTERFACE
// ========================================


// ========================================
// KEYBOARD INPUT
// ========================================

function handleKey(event) {
    if (event.key === "Enter" && !event.shiftKey) {
        event.preventDefault();
        void sendMessage();
    }
}


// ========================================
// SEND A TEXT MESSAGE
// ========================================

async function sendMessage() {
    if (evaluationFinished || isSessionBusy()) {
        return;
    }

    const text = input.value.trim();

    if (!text) return;

    addMessage(text, "user");
    input.value = "";

    await requestReply(text);
}


// ========================================
// DISPLAY A MESSAGE
// ========================================

function addMessage(text, type) {
    const message = document.createElement("div");

    message.className = `message ${type}`;

    const bubble = document.createElement("div");
    bubble.className = "bubble";
    bubble.textContent = text;

    message.appendChild(bubble);
    messages.appendChild(message);

    scrollToBottom();

    return message;
}


// ========================================
// SCROLL CHAT
// ========================================

function scrollToBottom() {
    messages.scrollTop = messages.scrollHeight;
}


// ========================================
// CLEAN GENERATED DIALOGUE
// ========================================

function cleanDialogue(answer) {
    return answer
        .replace(/\([^)]*\)/g, "")
        .replace(/\*[^*]*\*/g, "")
        .replace(
            /^\s*(?:mother|father|parent|character|assistant)\s*:\s*/i,
            ""
        )
        .trim()
        .replace(/^["“”]+|["“”]+$/g, "");
}


// ========================================
// AUDIO PLAYBACK
// ========================================

function playReplyAudio(audioUrl) {
    if (!audioUrl) return;

    const audio = new Audio(audioUrl);

    audio.play().catch((error) => {
        console.warn("Audio autoplay blocked:", error);
    });
}
