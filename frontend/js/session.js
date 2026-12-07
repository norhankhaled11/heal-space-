
// ========================================
// HEAL-SPACE — SESSION MANAGEMENT
// ========================================

// Shared UI elements
const input = document.getElementById("messageInput");
const messages = document.getElementById("messages");
const sendButton = document.getElementById("sendButton");
const micButton = document.getElementById("micButton");
const micIcon = document.getElementById("micIcon");

// Session configuration from index.html
const background = sessionStorage.getItem("background");
const diagnosis = sessionStorage.getItem("diagnosis") || "";
const roleToPlay = sessionStorage.getItem("roleToPlay");

// Conversation state shared with chat.js and voice.js
let conversationHistory = [];
let requestInProgress = false;
let activeRequestController = null;
let evaluationFinished = false;

// Do not allow chat access without session setup.
if (!background || !roleToPlay) {
    window.location.replace("index.html");
} else {
    document.getElementById("sceneRole").textContent = roleToPlay;
    document.getElementById("sceneBackground").textContent = background;
    document.querySelector(".scene-notes").open = window.matchMedia("(min-width: 761px)").matches;

    // Start recording the same session entered in the UI.
    window.HealEval.start({
        character: roleToPlay,
        background: background,
        diagnosis: diagnosis,
    }).catch((error) => {
        console.error(
            "Evaluation recording could not start:",
            error
        );
    });
}


// ========================================
// SESSION STATE HELPERS
// ========================================

function isSessionBusy() {
    return (
        requestInProgress ||
        isRecording ||
        transcriptionInFlight ||
        (voiceRequestController && !voiceReplyComplete)
    );
}

function disableChat() {
    input.disabled = true;
    sendButton.disabled = true;
    micButton.disabled = true;
}

function clearSessionStorage() {
    sessionStorage.removeItem("background");
    sessionStorage.removeItem("diagnosis");
    sessionStorage.removeItem("roleToPlay");
    sessionStorage.removeItem("evaluationSessionId");
}


// ========================================
// END SESSION
// ========================================

async function endSession() {
    if (evaluationFinished) return;

    if (isSessionBusy()) {
        alert(
            "Please finish the current message or recording first."
        );
        return;
    }

    const confirmed = confirm(
        "Are you sure you want to end this session?\n\n" +
        "Your recorded conversation will be saved."
    );

    if (!confirmed) return;

    const button = document.getElementById(
        "endSessionButton"
    );

    button.disabled = true;
    button.textContent = "Saving...";

    try {
        // Wait for queued recordings before closing.
        const result = await window.HealEval.finish();

        evaluationFinished = true;
        disableChat();

        alert(
            "Session ended successfully!\n" +
            "Saved exchanges: " + result.recorded_turns
        );

        clearSessionStorage();

        window.location.href = "index.html";

    } catch (error) {
        console.error("End session failed:", error);

        button.disabled = false;
        button.textContent = "End Session";

        alert(
            "Could not save the session: " +
            error.message
        );
    }
}


// ========================================
// NEW CHAT
// ========================================

async function newChat() {
    if (isSessionBusy()) {
        alert("Finish the current message first.");
        return;
    }

    const confirmed = confirm(
        "Start a new chat? This will end the current session."
    );

    if (!confirmed) return;

    try {
        // Also finish recording when using New Chat.
        await window.HealEval.finish();

        evaluationFinished = true;
        clearSessionStorage();

        window.location.href = "index.html";

    } catch (error) {
        console.error(error);
        alert(
            "Could not save the session. Please try again."
        );
    }
}
