from flask import Flask, render_template, request, jsonify, session
from deriv_analyzer import EnhancedDerivAnalyzer  # FIXED: deriv not derlv
import threading
import time
import json
from datetime import datetime
import os

app = Flask(_name_)
app.secret_key = 'deriv_analyzer_secret_key_2024'  # FIXED: deriv not derlv

# Initialize analyzer
analyzer = EnhancedDerivAnalyzer()
is_trained = False  # FIXED: is_trained not is_trading
signals_history = []

def initialize_analyzer():
    """Initialize the analyzer in background"""
    global is_trained
    print("🔄 Initializing Deriv Analyzer...")
    
    try:
        # Generate training data
        analyzer.generate_enhanced_data(2000)  # Reduced for faster startup
        
        # Train model
        print("📊 Training prediction model...")
        analyzer.train_model()
        
        is_trained = True
        print("✅ Analyzer ready!")
        print("🌐 Server is running: http://localhost:5000")
    except Exception as e:
        print(f"❌ Error initializing analyzer: {e}")

@app.route('/')
def index():
    """Main dashboard page"""
    return """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Deriv Analyzer</title>
        <style>
            body { font-family: Arial, sans-serif; margin: 40px; background: #f5f5f5; }
            .container { max-width: 800px; margin: 0 auto; background: white; padding: 30px; border-radius: 10px; box-shadow: 0 2px 10px rgba(0,0,0,0.1); }
            .signal { padding: 20px; margin: 20px 0; border-radius: 5px; text-align: center; font-size: 24px; font-weight: bold; }
            .buy { background: #d4edda; color: #155724; border: 2px solid #c3e6cb; }
            .sell { background: #f8d7da; color: #721c24; border: 2px solid #f5c6cb; }
            .confidence-high { color: #28a745; }
            .confidence-medium { color: #ffc107; }
            .confidence-low { color: #dc3545; }
            button { padding: 10px 20px; font-size: 16px; margin: 10px; cursor: pointer; }
            .info { background: #d1ecf1; padding: 15px; border-radius: 5px; margin: 10px 0; }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>🎯 Deriv Market Analyzer</h1>
            <div class="info">
                <p><strong>Disclaimer:</strong> This is for educational purposes only. Trading involves high risk.</p>
            </div>
            
            <div id="status">Status: Loading...</div>
            <div id="signal"></div>
            
            <button onclick="getSignal()">Get Current Signal</button>
            <button onclick="startAutoRefresh()">Start Auto-Refresh (10s)</button>
            <button onclick="stopAutoRefresh()">Stop Auto-Refresh</button>
            
            <div id="results"></div>
        </div>

        <script>
            let refreshInterval = null;
            
            function updateStatus(message) {
                document.getElementById('status').innerHTML = 'Status: ' + message;
            }
            
            async function getSignal() {
                updateStatus('Analyzing market...');
                try {
                    const response = await fetch('/api/signal');
                    const data = await response.json();
                    
                    if (data.error) {
                        document.getElementById('signal').innerHTML = <div class="signal">Error: ${data.error}</div>;
                        return;
                    }
                    
                    const signalClass = data.signal === 'BUY' ? 'buy' : 'sell';
                    const confidenceClass = confidence-${data.confidence_category.toLowerCase()};
                    
                    document.getElementById('signal').innerHTML = `
                        <div class="signal ${signalClass}">
                            <div>Signal: ${data.signal}</div>
                            <div class="${confidenceClass}">Confidence: ${data.final_confidence} (${data.confidence_category})</div>
                            <div>UP Probability: ${(data.probability_up * 100).toFixed(1)}%</div>
                            <div>DOWN Probability: ${(data.probability_down * 100).toFixed(1)}%</div>
                            <div>Current Price: ${data.current_price}</div>
                        </div>
                    `;
                    
                    updateStatus('Ready');
                    
                } catch (error) {
                    updateStatus('Error: ' + error.message);
                }
            }
            
            function startAutoRefresh() {
                if (refreshInterval) clearInterval(refreshInterval);
                refreshInterval = setInterval(getSignal, 10000);
                updateStatus('Auto-refresh started (10s intervals)');
                getSignal(); // Get immediate signal
            }
            
            function stopAutoRefresh() {
                if (refreshInterval) clearInterval(refreshInterval);
                refreshInterval = null;
                updateStatus('Auto-refresh stopped');
            }
            
            // Initialize on load
            window.addEventListener('load', function() {
                checkStatus();
                setInterval(checkStatus, 2000);
            });
            
            async function checkStatus() {
                try {
                    const response = await fetch('/api/status');
                    const data = await response.json();
                    updateStatus(data.status);
                } catch (error) {
                    updateStatus('Connection error');
                }
            }
        </script>
    </body>
    </html>
    """

@app.route('/api/status')
def api_status():
    """API endpoint for system status"""
    return jsonify({
        'status': 'ready' if is_trained else 'initializing',
        'model_trained': is_trained,
        'signals_generated': len(signals_history),
        'timestamp': datetime.now().isoformat()
    })

@app.route('/api/signal')
def api_signal():
    """API endpoint to get current signal"""
    if not is_trained:
        return jsonify({'error': 'Analyzer not ready yet. Please wait...'}), 503
    
    try:
        # Generate new signal
        signal = analyzer.get_signal()
        signal['timestamp'] = datetime.now().isoformat()
        signal['id'] = len(signals_history) + 1
        
        # Add to history (keep last 100 signals)
        signals_history.append(signal)
        if len(signals_history) > 100:
            signals_history.pop(0)
        
        return jsonify(signal)
    except Exception as e:
        return jsonify({'error': f'Analysis error: {str(e)}'}), 500

@app.route('/api/history')
def api_history():
    """API endpoint to get signal history"""
    return jsonify({
        'signals': signals_history[-10:],  # Last 10 signals
        'total_count': len(signals_history)
    })

if _name_ == '_main_':
    # Start initialization in background
    print("🚀 Starting Deriv Market Analyzer...")
    thread = threading.Thread(target=initialize_analyzer)
    thread.daemon = True
    thread.start()
    
    # Run Flask app
    print("🔧 Starting Flask development server...")
    print("📍 Access at: http://localhost:5000")
    print("🛑 Press Ctrl+C to stop")
    
    app.run(host='127.0.0.1', port=5000, debug=True)