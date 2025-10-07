from flask_app import app
from waitress import serve

if _name_ == '_main_':
    print("🚀 Starting Production Server...")
    print("📍 Access at: http://0.0.0.0:8080")
    print("🔧 Production mode: ON")
    print("🛑 Press Ctrl+C to stop")
    
    serve(app, host='0.0.0.0', port=8080, threads=4)