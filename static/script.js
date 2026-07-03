document.addEventListener('DOMContentLoaded', () => {
    const form = document.getElementById('analyze-form');
    const input = document.getElementById('article-input');
    const btn = document.getElementById('analyze-btn');
    const btnText = btn.querySelector('.btn-text');
    const spinner = btn.querySelector('.spinner');
    
    const resultsContainer = document.getElementById('results-container');
    const predictionCard = document.getElementById('prediction-card');
    const predictionValue = document.getElementById('prediction-value');
    const confidenceValue = document.getElementById('confidence-value');
    const explanationContent = document.getElementById('explanation-content');

    form.addEventListener('submit', async (e) => {
        e.preventDefault();
        
        const text = input.value.trim();
        if (!text) return;

        // Set Loading State
        setLoadingState(true);

        try {
            const response = await fetch('/api/analyze', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ article: text })
            });

            if (!response.ok) {
                throw new Error(`Server error: ${response.status}`);
            }

            const data = await response.json();
            displayResults(data);
        } catch (error) {
            console.error("Analysis failed:", error);
            explanationContent.innerHTML = `<p style="color: #ef4444;">Analysis failed. Please make sure the backend model is properly loaded and running.</p>`;
            resultsContainer.classList.remove('hidden');
        } finally {
            setLoadingState(false);
        }
    });

    function setLoadingState(isLoading) {
        if (isLoading) {
            btn.disabled = true;
            btnText.classList.add('hidden');
            spinner.classList.remove('hidden');
            resultsContainer.classList.add('hidden');
        } else {
            btn.disabled = false;
            btnText.classList.remove('hidden');
            spinner.classList.add('hidden');
        }
    }

    function displayResults(data) {
        // Reset classes
        predictionCard.className = 'card prediction-card';
        
        // Update Prediction
        predictionValue.textContent = data.prediction;
        if (data.prediction.toLowerCase().includes('fake')) {
            predictionCard.classList.add('prediction-fake');
        } else {
            predictionCard.classList.add('prediction-true');
        }

        // Animate Confidence Counter
        animateValue(confidenceValue, 0, data.confidence_score, 1000);

        // Update Explanation
        // using marked.js to render any markdown correctly
        explanationContent.innerHTML = marked.parse(data.explanation);

        // Show Results
        resultsContainer.classList.remove('hidden');
        
        // Small delay to ensure the DOM updates before scrolling
        setTimeout(() => {
            resultsContainer.scrollIntoView({ behavior: 'smooth', block: 'start' });
        }, 100);
    }

    // Helper to animate the confidence percentage
    function animateValue(obj, start, end, duration) {
        let startTimestamp = null;
        const step = (timestamp) => {
            if (!startTimestamp) startTimestamp = timestamp;
            const progress = Math.min((timestamp - startTimestamp) / duration, 1);
            // Ease out cubic
            const easeOut = 1 - Math.pow(1 - progress, 3);
            
            obj.innerHTML = (progress === 1 ? end : (start + easeOut * (end - start))).toFixed(1);
            
            if (progress < 1) {
                window.requestAnimationFrame(step);
            }
        };
        window.requestAnimationFrame(step);
    }
});
