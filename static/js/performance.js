const performanceData = window.studyPerformance;

if (performanceData && window.Chart) {
  const trendCanvas = document.getElementById("score-trend-chart");
  if (trendCanvas) {
    new Chart(trendCanvas, {
      type: "line",
      data: {
        labels: performanceData.trendLabels,
        datasets: [{
          data: performanceData.trendScores,
          borderColor: "#7565d0",
          backgroundColor: "rgba(117, 101, 208, 0.1)",
          fill: true,
          tension: 0.35,
          pointRadius: 4,
          pointBackgroundColor: "#7565d0"
        }]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { display: false },
          tooltip: {
            callbacks: {
              label: (context) => {
                const quizName = performanceData.trendQuizNames[context.dataIndex];
                return `${quizName}: ${context.parsed.y}%`;
              }
            }
          }
        },
        scales: {
          y: {
            beginAtZero: true,
            max: 100,
            ticks: { callback: value => `${value}%` }
          },
          x: {
            grid: { display: false },
            ticks: { maxRotation: 0, autoSkip: true }
          }
        }
      }
    });
  }

  const subjectCanvas = document.getElementById("subject-performance-chart");
  if (subjectCanvas) {
    const palette = ["#5d78dd", "#8067d2", "#58a786", "#d19a50"];
    new Chart(subjectCanvas, {
      type: "bar",
      data: {
        labels: performanceData.subjectLabels,
        datasets: [{
          data: performanceData.subjectScores,
          backgroundColor: performanceData.subjectLabels.map(
            (_label, index) => palette[index % palette.length]
          ),
          borderRadius: 5,
          maxBarThickness: 30
        }]
      },
      options: {
        indexAxis: "y",
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { display: false },
          tooltip: {
            callbacks: {
              label: (context) => {
                const count = performanceData.subjectQuizCounts[context.dataIndex];
                const quizWord = count === 1 ? "quiz" : "quizzes";
                return `Average: ${context.parsed.x}% · ${count} ${quizWord}`;
              }
            }
          }
        },
        scales: {
          x: {
            beginAtZero: true,
            max: 100,
            ticks: { callback: value => `${value}%` }
          },
          y: { grid: { display: false } }
        }
      }
    });
  }
}
