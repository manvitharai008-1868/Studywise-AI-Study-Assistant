const flashcardGeneratorForm = document.getElementById("flashcard-generator-form");

if (flashcardGeneratorForm) {
  flashcardGeneratorForm.addEventListener("submit", () => {
    const button = document.getElementById("generate-flashcards-button");
    const loading = document.getElementById("flashcard-generation-loading");
    const label = flashcardGeneratorForm.querySelector(".flashcard-generate-label");

    button.disabled = true;
    button.setAttribute("aria-busy", "true");
    label.hidden = true;
    loading.hidden = false;
  });
}

const flashcardScene = document.getElementById("flashcard-scene");

if (flashcardScene) {
  const cards = JSON.parse(document.getElementById("flashcard-data").textContent);
  const frontText = document.getElementById("flashcard-front-text");
  const backText = document.getElementById("flashcard-back-text");
  const frontFace = document.getElementById("flashcard-front-face");
  const backFace = document.getElementById("flashcard-back-face");
  const progressLabel = document.getElementById("flashcard-progress-label");
  const progressTrack = document.querySelector(".flashcard-progress-track");
  const progressBar = document.getElementById("flashcard-progress-bar");
  const previousButton = document.getElementById("previous-flashcard");
  const nextButton = document.getElementById("next-flashcard");
  const answerButton = document.getElementById("show-flashcard-answer");
  const shuffleButton = document.getElementById("shuffle-flashcards");
  let currentCard = 0;

  function setFlipped(flipped) {
    flashcardScene.classList.toggle("is-flipped", flipped);
    flashcardScene.setAttribute("aria-pressed", String(flipped));
    flashcardScene.setAttribute(
      "aria-label",
      flipped ? "Flashcard answer. Show question." : "Flashcard front. Show answer."
    );
    frontFace.setAttribute("aria-hidden", String(flipped));
    backFace.setAttribute("aria-hidden", String(!flipped));
    answerButton.textContent = flipped ? "Hide answer" : "Show answer";
  }

  function showCard(index) {
    currentCard = index;
    setFlipped(false);
    frontText.textContent = cards[currentCard].front;
    backText.textContent = cards[currentCard].back;
    progressLabel.textContent = `Card ${currentCard + 1} of ${cards.length}`;
    progressTrack.setAttribute("aria-valuenow", String(currentCard + 1));
    progressBar.style.width = `${((currentCard + 1) / cards.length) * 100}%`;
    previousButton.disabled = currentCard === 0;
    nextButton.disabled = currentCard === cards.length - 1;
  }

  flashcardScene.addEventListener("click", () => {
    setFlipped(!flashcardScene.classList.contains("is-flipped"));
  });
  answerButton.addEventListener("click", () => {
    setFlipped(!flashcardScene.classList.contains("is-flipped"));
  });
  previousButton.addEventListener("click", () => {
    if (currentCard > 0) showCard(currentCard - 1);
  });
  nextButton.addEventListener("click", () => {
    if (currentCard < cards.length - 1) showCard(currentCard + 1);
  });
  shuffleButton.addEventListener("click", () => {
    for (let index = cards.length - 1; index > 0; index -= 1) {
      const swapIndex = Math.floor(Math.random() * (index + 1));
      [cards[index], cards[swapIndex]] = [cards[swapIndex], cards[index]];
    }
    showCard(0);
  });
  showCard(0);
}
