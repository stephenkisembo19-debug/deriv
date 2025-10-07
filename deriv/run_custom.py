from flask_app import app
import sys

if _name_ == '_main_':
    # Get port from command line or use default
    port = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 5000
    
    print(f"🚀 Starting Custom Flask Server...")
    print(f"📍 Access at: http://127.0.0.1:{port}")
    print(f"🔧 Configuration: Custom port {port}")
    print("🛑 Press Ctrl+C to stop")
    
    app.run(host='127.0.0.1', port=port, debug=True)