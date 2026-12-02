const form = document.querySelector('#prediction-form');
const result = document.querySelector('#prediction-result');
const errorMessage = document.querySelector('#form-error');
const submitButton = form.querySelector('button[type="submit"]');

function formatNumber(value, digits = 2) {
  return new Intl.NumberFormat(undefined, { maximumFractionDigits: digits }).format(value);
}

async function loadMetrics() {
  const response = await fetch('/api/metrics');
  if (!response.ok) {
    throw new Error('Could not load model metrics.');
  }

  const data = await response.json();
  document.querySelector('#test-r2').textContent = formatNumber(data.test.R2 * 100, 4) + '%';
  document.querySelector('#test-mae').textContent = formatNumber(data.test.MAE);
  document.querySelector('#test-rmse').textContent = formatNumber(data.test.RMSE);
  document.querySelector('#model-name').textContent = data.selected_model;
  document.querySelector('#cv-score').textContent = 'CV R² ' + formatNumber(data.cv_r2[data.selected_model] * 100, 4) + '%';
}

form.addEventListener('submit', async (event) => {
  event.preventDefault();
  result.hidden = true;
  errorMessage.hidden = true;
  submitButton.disabled = true;
  submitButton.querySelector('span:first-child').textContent = 'Calculating…';

  const formValues = new FormData(form);
  const inputs = Object.fromEntries(
    [...formValues.entries()].map(([key, value]) => [key, Number(value)])
  );

  try {
    const response = await fetch('/api/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(inputs),
    });
    const data = await response.json();

    if (!response.ok) {
      throw new Error(data.error || 'The model could not make a prediction.');
    }

    document.querySelector('#prediction-value').textContent = formatNumber(data.prediction) + ' units';
    document.querySelector('#result-model').textContent = 'Predicted by ' + data.model;
    result.hidden = false;
  } catch (error) {
    errorMessage.textContent = error.message || 'Could not reach the prediction service. Check that the local app is running.';
    errorMessage.hidden = false;
  } finally {
    submitButton.disabled = false;
    submitButton.querySelector('span:first-child').textContent = 'Calculate estimate';
  }
});

document.querySelector('#dismiss-result').addEventListener('click', () => {
  result.hidden = true;
});

loadMetrics().catch((error) => {
  errorMessage.textContent = error.message;
  errorMessage.hidden = false;
});
