const chatForm = document.getElementById("chat-question-form");
const chatHistory = document.getElementById("chat-history");

if (chatHistory) {
  chatHistory.scrollTop = chatHistory.scrollHeight;
}

if (chatForm) {
  const questionInput = document.getElementById("chat-question");
  const sendButton = document.getElementById("send-chat-question");
  const sendLabel = chatForm.querySelector(".chat-send-label");
  const loadingLabel = document.getElementById("chat-send-loading");

  chatForm.addEventListener("submit", () => {
    sendButton.disabled = true;
    sendButton.setAttribute("aria-busy", "true");
    sendLabel.hidden = true;
    loadingLabel.hidden = false;
  });

  questionInput.addEventListener("keydown", event => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      chatForm.requestSubmit();
    }
  });
}
