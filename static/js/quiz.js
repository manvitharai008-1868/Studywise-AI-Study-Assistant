const quizForm = document.getElementById("quiz-form");

if (quizForm) {
  const questions = Array.from(quizForm.querySelectorAll(".quiz-question"));
  const counter = document.getElementById("quiz-question-counter");
  const progressBar = document.getElementById("quiz-progress-bar");
  const previousButton = document.getElementById("previous-question");
  const nextButton = document.getElementById("next-question");
  const submitButton = document.getElementById("submit-quiz");
  let currentQuestion = 0;

  function showQuestion(index) {
    currentQuestion = index;
    questions.forEach((question, questionIndex) => {
      question.hidden = questionIndex !== currentQuestion;
    });
    counter.textContent = `Question ${currentQuestion + 1} of ${questions.length}`;
    progressBar.style.width = `${((currentQuestion + 1) / questions.length) * 100}%`;
    previousButton.disabled = currentQuestion === 0;
    nextButton.hidden = currentQuestion === questions.length - 1;
    submitButton.hidden = currentQuestion !== questions.length - 1;
  }

  previousButton.addEventListener("click", () => {
    if (currentQuestion > 0) showQuestion(currentQuestion - 1);
  });
  nextButton.addEventListener("click", () => {
    if (currentQuestion < questions.length - 1) showQuestion(currentQuestion + 1);
  });
  showQuestion(0);
}
