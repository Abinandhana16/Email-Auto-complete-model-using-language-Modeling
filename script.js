// script.js

// Grab elements from the DOM
const emailInput = document.getElementById('emailInput');
const suggestionList = document.getElementById('suggestionList');

/**
 * Event Listener specifically tracking 'input' (every time the user types).
 * It uses a debounce wrapper so that we don't bombard Flask with API calls on every letter typed.
 */
emailInput.addEventListener('input', debounce(async function () {
    const text = emailInput.value.trim();

    // Reset suggestions if box is empty
    if (text.length === 0) {
        suggestionList.innerHTML = '<li class="placeholder-text">Waiting for input...</li>';
        return;
    }

    try {
        // Send a POST request to our Python Flask backend mapping the `/predict` route
        const response = await fetch('/predict', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json' // Inform server we are sending JSON payload
            },
            body: JSON.stringify({ text: text }) // Pass typed sentence
        });

        // Parse the JSON representation of the predictions
        const data = await response.json();
        const predictions = data.predictions;

        // Clear the previous suggestions out of the box
        suggestionList.innerHTML = '';

        // If the model successfully suggested words
        if (predictions && predictions.length > 0) {

            // Loop through top 3 predictions and generate HTML elements
            predictions.forEach(word => {
                const li = document.createElement('li');
                li.className = 'fade-in';

                const span = document.createElement('span');
                span.textContent = word;
                li.appendChild(span);

                // Add a click mechanic to append word automatically
                li.onclick = () => {
                    // Append word + a space
                    emailInput.value = text + ' ' + word + ' ';
                    emailInput.focus();

                    // After clicking, trigger the input event manually to fetch new predictions immediately!
                    emailInput.dispatchEvent(new Event('input'));
                };

                // Attach the UI element to the display container
                suggestionList.appendChild(li);
            });
        } else {
            // Model doesn't know what to guess
            suggestionList.innerHTML = '<li class="placeholder-text fade-in">No suggestions available.</li>';
        }

    } catch (error) {
        console.error("Error communicating with Flask API:", error);
    }
}, 300)); // 300 millisecond delay for debounce

/**
 * Basic Debounce Algorithm:
 * Postpones the execution of an API call until after 'delay' ms have elapsed
 * since the last time the user struck a key. This optimizes performance.
 */
function debounce(func, delay) {
    let timeout;
    return function (...args) {
        clearTimeout(timeout);
        timeout = setTimeout(() => func.apply(this, args), delay);
    };
}
