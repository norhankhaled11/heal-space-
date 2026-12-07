
// ========================================
// HEAL-SPACE — VOICE INTERACTION
// ========================================

let mediaRecorder = null;
let audioChunks = [];
let isRecording = false;
let recognition = null;

let voiceTranscript = "";
let voiceMessageBubble = null;
let voiceReplyBubble = null;

let voiceRequestController = null;
let voiceRequestText = "";

let voiceDebounceTimer = null;
let voiceReplyComplete = false;
let voiceReplyText = "";

let voiceRetrievalContext = [];
let voiceRetrievalSources = [];
let voiceChatModel = null;
let voiceAudioUrl = null;

let voiceFinalized = false;
let voiceHistoryCommitted = false;

let transcriptionTimer = null;
let transcriptionInFlight = false;
let transcriptionRevision = 0;
let pendingFinalTranscription = false;
let lastTranscriptionRevision = -1;


// ========================================
// COMMIT COMPLETED VOICE EXCHANGE
// ========================================

function commitVoiceTurn() {
    if (
        !voiceFinalized ||
        !voiceReplyComplete ||
        voiceHistoryCommitted ||
        !voiceTranscript.trim() ||
        !voiceReplyText.trim()
    ) {
        return;
    }

    conversationHistory.push({
        role: "user",
        content: voiceTranscript,
    });

    conversationHistory.push({
        role: "assistant",
        content: voiceReplyText,
    });

    voiceHistoryCommitted = true;

    void window.HealEval.recordTurn(
        voiceTranscript,
        voiceReplyText,
        voiceRetrievalContext,
        voiceRetrievalSources,
        voiceChatModel
    );

    if (voiceAudioUrl) {
        playReplyAudio(voiceAudioUrl);
    }
}


// ========================================
// GENERATE AI REPLY TO SPEECH
// ========================================

function startVoiceReply(transcript) {
    if (
        !transcript ||
        requestInProgress ||
        evaluationFinished
    ) {
        return;
    }

    if (
        voiceRequestText === transcript &&
        (voiceRequestController || voiceReplyComplete)
    ) {
        return;
    }

    if (voiceRequestController) {
        voiceRequestController.abort();
    }

    voiceRequestController = new AbortController();
    voiceRequestText = transcript;

    voiceReplyComplete = false;
    voiceReplyText = "";
    voiceRetrievalContext = [];
    voiceRetrievalSources = [];
    voiceChatModel = null;
    voiceAudioUrl = null;
    voiceHistoryCommitted = false;

    if (!voiceReplyBubble) {
        voiceReplyBubble = addMessage("...", "bot");
    } else {
        voiceReplyBubble.querySelector(".bubble")
            .textContent = "...";
    }

    const controller = voiceRequestController;

    requestReply(transcript, {
        bubble: voiceReplyBubble,
        controller,
        commitHistory: false,
        lockInput: false,
        playAudio: false,
    }).then((result) => {
        if (
            controller.signal.aborted ||
            result === null
        ) {
            return;
        }

        voiceReplyText = result.answer;
        voiceAudioUrl = result.audioUrl;

        voiceRetrievalContext =
            result.retrievalContext || [];

        voiceRetrievalSources =
            result.retrievalSources || [];
        voiceChatModel = result.chatModel;

        voiceReplyComplete = true;

        commitVoiceTurn();

    }).catch((error) => {
        console.error("Voice reply failed:", error);
    }).finally(() => {
        if (voiceRequestController === controller) {
            voiceRequestController = null;
        }
    });
}


// ========================================
// UPDATE RECOGNIZED SPEECH
// ========================================

function updateVoiceTranscript(transcript, isFinal) {
    transcript = transcript.trim();

    if (isFinal) {
        voiceFinalized = true;
    }

    if (!transcript) return;

    if (!voiceMessageBubble) {
        voiceMessageBubble = addMessage(
            transcript,
            "user"
        );
    }

    if (transcript !== voiceTranscript) {
        voiceTranscript = transcript;

        voiceReplyComplete = false;
        voiceHistoryCommitted = false;

        voiceMessageBubble.querySelector(".bubble")
            .textContent = transcript;

        if (voiceRequestController) {
            voiceRequestController.abort();
        }

        clearTimeout(voiceDebounceTimer);

        voiceDebounceTimer = setTimeout(
            () => startVoiceReply(voiceTranscript),
            isFinal ? 0 : 700
        );

    } else if (isFinal) {
        clearTimeout(voiceDebounceTimer);

        startVoiceReply(transcript);
        commitVoiceTurn();
    }
}


// ========================================
// BROWSER SPEECH RECOGNITION
// ========================================

function startLocalRecognition() {
    const Recognition =
        window.SpeechRecognition ||
        window.webkitSpeechRecognition;

    if (!Recognition) return false;

    const candidate = new Recognition();

    if (!("processLocally" in candidate)) {
        return false;
    }

    candidate.processLocally = true;
    candidate.continuous = true;
    candidate.interimResults = true;
    candidate.lang = "en-US";

    recognition = candidate;

    voiceTranscript = "";
    voiceFinalized = false;
    voiceHistoryCommitted = false;
    voiceReplyComplete = false;
    voiceRequestText = "";
    voiceReplyBubble = null;

    let recognitionFailed = false;

    voiceMessageBubble = addMessage(
        "Listening…",
        "user"
    );

    candidate.onresult = (event) => {
        let transcript = "";

        for (
            let i = 0;
            i < event.results.length;
            i += 1
        ) {
            transcript += event.results[i][0].transcript;
        }

        const last = event.results.length - 1;

        const isFinal =
            last >= 0 &&
            event.results[last].isFinal;

        updateVoiceTranscript(
            transcript,
            isFinal
        );
    };

    candidate.onerror = (event) => {
        if (event.error === "no-speech") return;

        console.error(
            "Browser speech recognition failed:",
            event.error
        );

        recognitionFailed = true;
    };

    candidate.onend = () => {
        isRecording = false;
        micIcon.textContent = "🎤";

        if (recognitionFailed) {
            if (voiceRequestController) {
                voiceRequestController.abort();
            }

            if (voiceMessageBubble) {
                voiceMessageBubble.remove();
            }

            voiceMessageBubble = null;
            voiceReplyBubble = null;
            voiceTranscript = "";
            recognition = null;

            startWhisperRecording().catch((error) => {
                console.error(error);

                alert(
                    "Microphone access denied or unavailable."
                );
            });

            return;
        }

        if (!voiceTranscript && voiceMessageBubble) {
            voiceMessageBubble.remove();
            voiceMessageBubble = null;
        }

        voiceFinalized = true;

        clearTimeout(voiceDebounceTimer);

        if (voiceTranscript) {
            startVoiceReply(voiceTranscript);
        }

        commitVoiceTurn();
    };

    candidate.start();

    isRecording = true;
    micIcon.textContent = "⏹️";

    return true;
}


// ========================================
// WHISPER RECORDING FALLBACK
// ========================================

async function startWhisperRecording() {
    const stream =
        await navigator.mediaDevices.getUserMedia({
            audio: true,
        });

    voiceTranscript = "";
    voiceFinalized = false;
    voiceHistoryCommitted = false;
    voiceReplyComplete = false;
    voiceRequestText = "";
    voiceReplyBubble = null;

    voiceMessageBubble = addMessage(
        "Listening…",
        "user"
    );

    transcriptionRevision = 0;
    lastTranscriptionRevision = -1;
    pendingFinalTranscription = false;

    mediaRecorder = new MediaRecorder(stream);
    audioChunks = [];

    mediaRecorder.ondataavailable = (event) => {
        if (event.data.size) {
            audioChunks.push(event.data);
            transcriptionRevision += 1;

            scheduleLocalTranscription();
        }
    };

    mediaRecorder.onstop = () => {
        stream.getTracks().forEach(
            (track) => track.stop()
        );

        isRecording = false;
        micIcon.textContent = "🎤";

        if (audioChunks.length) {
            scheduleLocalTranscription(true);
        } else {
            voiceFinalized = true;

            if (voiceMessageBubble) {
                voiceMessageBubble.remove();
            }
        }
    };

    mediaRecorder.start(1200);

    isRecording = true;
    micIcon.textContent = "⏹️";
}


// ========================================
// SCHEDULE WHISPER TRANSCRIPTION
// ========================================

function scheduleLocalTranscription(isFinal = false) {
    clearTimeout(transcriptionTimer);

    if (transcriptionInFlight) {
        pendingFinalTranscription ||= isFinal;
        return;
    }

    if (isFinal) {
        void transcribeRecording(true);
    } else {
        transcriptionTimer = setTimeout(() => {
            void transcribeRecording(false);
        }, 350);
    }
}


// ========================================
// TRANSCRIBE USING FLASK /transcribe
// ========================================

async function transcribeRecording(isFinal) {
    if (transcriptionInFlight) {
        pendingFinalTranscription ||= isFinal;
        return;
    }

    if (!audioChunks.length) return;

    // Avoid retranscribing unchanged audio unless final.
    if (
        !isFinal &&
        lastTranscriptionRevision === transcriptionRevision
    ) {
        return;
    }

    transcriptionInFlight = true;

    const revision = transcriptionRevision;

    const audio = new Blob(audioChunks, {
        type: mediaRecorder.mimeType || "audio/webm",
    });

    const formData = new FormData();

    formData.append(
        "audio",
        audio,
        "recording.webm"
    );

    try {
        const response = await fetch("/transcribe", {
            method: "POST",
            body: formData,
        });

        const body = await response.text();

        let data;

        try {
            data = JSON.parse(body);
        } catch {
            throw new Error(
                body ||
                `Transcription failed (${response.status})`
            );
        }

        if (!response.ok) {
            throw new Error(
                data.error ||
                `Transcription failed (${response.status})`
            );
        }

        lastTranscriptionRevision = revision;

        if (data.text) {
            updateVoiceTranscript(
                data.text,
                isFinal
            );

        } else if (isFinal) {
            voiceFinalized = true;
            commitVoiceTurn();
        }

    } catch (error) {
        console.error(error);

        if (isFinal) {
            voiceFinalized = true;

            addMessage(
                `Transcription failed: ${error.message}`,
                "bot"
            );
        }

    } finally {
        transcriptionInFlight = false;

        const shouldFinalize =
            pendingFinalTranscription;

        pendingFinalTranscription = false;

        if (shouldFinalize) {
            void transcribeRecording(true);

        } else if (
            isRecording &&
            transcriptionRevision > revision
        ) {
            scheduleLocalTranscription();
        }
    }
}


// ========================================
// MICROPHONE BUTTON
// ========================================

micButton.addEventListener("click", async () => {
    if (
        requestInProgress ||
        evaluationFinished ||
        (!isRecording && isSessionBusy())
    ) {
        return;
    }

    if (!isRecording) {
        try {
            if (startLocalRecognition()) return;

            await startWhisperRecording();

        } catch (error) {
            console.error(error);

            alert(
                "Microphone access denied or unavailable."
            );
        }

    } else if (recognition) {
        recognition.stop();
        recognition = null;

    } else if (
        mediaRecorder &&
        mediaRecorder.state !== "inactive"
    ) {
        mediaRecorder.stop();
        isRecording = false;
    }
});

// The patient speaks first.
input.focus();
