"""Speech-to-Text Widget for marimo notebooks.

Based on motalk by koaning, with bug fixes for transcript accumulation.
"""

from anywidget import AnyWidget
import traitlets


class SpeechToTextWidget(AnyWidget):
    """WebKit Speech API widget with proper transcript buffering."""

    transcript = traitlets.Unicode("").tag(sync=True)
    listening = traitlets.Bool(False).tag(sync=True)

    _esm = """
    function render({ model, el }) {
      const container = document.createElement('div');
      container.className = 'speech-container';

      const display = document.createElement('div');
      display.className = 'transcript-display';
      display.textContent = model.get('transcript') || 'Transcript will appear here...';

      const button = document.createElement('button');
      button.className = 'speech-button';
      button.textContent = 'Start Listening';

      const status = document.createElement('div');
      status.className = 'status-indicator';
      status.textContent = 'Not listening';

      container.appendChild(status);
      container.appendChild(display);
      container.appendChild(button);
      el.appendChild(container);

      let recognition = null;
      // Buffer to accumulate final transcripts across onresult events
      let transcriptBuffer = '';
      // Track last interim for syncing on end
      let lastInterim = '';

      try {
        const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
        recognition = new SpeechRecognition();
        recognition.continuous = true;
        recognition.interimResults = true;

        recognition.onstart = () => {
          status.textContent = 'Listening...';
          status.classList.add('active');
          button.textContent = 'Stop Listening';
          // Clear buffers on new session
          transcriptBuffer = '';
          lastInterim = '';
          model.set('listening', true);
          model.save_changes();
        };

        recognition.onresult = (event) => {
          let interimTranscript = '';
          let hadFinalResult = false;

          for (let i = event.resultIndex; i < event.results.length; i++) {
            const text = event.results[i][0].transcript;
            if (event.results[i].isFinal) {
              transcriptBuffer += text;
              lastInterim = '';  // Clear interim since it's now final
              hadFinalResult = true;
            } else {
              interimTranscript += text;
            }
          }

          // Track interim for potential sync on end
          lastInterim = interimTranscript;

          // Show buffer + current interim in UI
          const fullTranscript = transcriptBuffer + interimTranscript;
          display.textContent = fullTranscript || 'Transcript will appear here...';

          // Only sync to Python when THIS event had final results
          if (hadFinalResult) {
            model.set('transcript', transcriptBuffer.trim());
            model.save_changes();
          }
        };

        recognition.onerror = (event) => {
          console.error('Speech recognition error', event.error);
          status.textContent = 'Error: ' + event.error;
          status.classList.remove('active');
          button.textContent = 'Start Listening';
          model.set('listening', false);
          model.save_changes();
        };

        recognition.onend = () => {
          status.textContent = 'Not listening';
          status.classList.remove('active');
          button.textContent = 'Start Listening';
          // Include any pending interim text in the buffer
          if (lastInterim) {
            transcriptBuffer += lastInterim;
            lastInterim = '';
          }
          // Always sync final transcript when stopping (even if empty, to trigger reactivity)
          const finalTranscript = transcriptBuffer.trim();
          model.set('transcript', finalTranscript);
          model.set('listening', false);
          model.save_changes();
        };

      } catch (error) {
        console.error('Speech recognition not supported', error);
        status.textContent = 'Speech recognition not supported in this browser';
        button.disabled = true;
      }

      const toggleListening = () => {
        if (!recognition) return;
        if (model.get('listening')) {
          recognition.stop();
        } else {
          recognition.start();
        }
      };

      button.addEventListener('click', toggleListening);

      model.on('change:listening', () => {
        const isListening = model.get('listening');
        const currentlyListening = recognition && status.textContent === 'Listening...';
        if (isListening !== currentlyListening) {
          if (isListening) {
            if (recognition) recognition.start();
          } else {
            if (recognition) recognition.stop();
          }
        }
        button.textContent = isListening ? 'Stop Listening' : 'Start Listening';
        status.textContent = isListening ? 'Listening...' : 'Not listening';
        status.classList.toggle('active', isListening);
      });

      model.on('change:transcript', () => {
        const t = model.get('transcript');
        display.textContent = t || 'Transcript will appear here...';
        // Sync buffer with model if set from Python
        if (t) {
          transcriptBuffer = t;
          lastInterim = '';
        }
      });
    }

    export default {render};
    """

    _css = """
    .speech-container {
      padding: 16px;
      border: 1px solid #ccc;
      border-radius: 8px;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Arial, sans-serif;
      background: #f8f9fa;
      max-width: 500px;
      text-align: center;
    }

    .transcript-display {
      font-size: 16px;
      margin: 16px 0;
      padding: 12px;
      min-height: 100px;
      border: 1px solid #ddd;
      border-radius: 4px;
      background: white;
      text-align: left;
      overflow-y: auto;
      color: #212529;
    }

    .speech-button {
      padding: 10px 20px;
      background: #4285f4;
      color: white;
      border: none;
      border-radius: 4px;
      font-size: 16px;
      cursor: pointer;
      transition: background 0.2s;
    }

    .speech-button:hover {
      background: #2b6cb0;
    }

    .speech-button:active {
      transform: scale(0.98);
    }

    .speech-button:disabled {
      background: #cccccc;
      cursor: not-allowed;
    }

    .status-indicator {
      font-size: 14px;
      color: #666;
      margin-bottom: 8px;
    }

    .status-indicator.active {
      color: #d23;
      font-weight: bold;
    }
    """
