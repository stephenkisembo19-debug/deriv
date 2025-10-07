from flask_app import app

if _name_ == '_main_':
    print("🚀 Starting Flask Development Server...")
    print("📍 Access at: http://127.0.0.1:5000")
    print("🔧 Debug mode: ON")
    print("🛑 Press Ctrl+C to stop")
    
    app.run(host='127.0.0.1', port=5000, debug=True)