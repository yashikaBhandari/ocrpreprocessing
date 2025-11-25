# 🌐 OCR Preprocessing Web Application

Beautiful, intuitive web interface for testing image and PDF preprocessing pipelines.

## ✨ Features

### 📁 File Upload
- **Drag & Drop** - Simply drag files into the browser
- **Click to Upload** - Traditional file picker
- **Format Support** - Images (JPG, PNG, etc.) and PDF files
- **Multi-page PDF** - Automatic page extraction and processing

### ⚙️ Pipeline Configurations

#### Quick Presets
1. **🎯 Default** - Standard preprocessing pipeline
   - Derasterize → Orientation → Denoise → Enhance → Binarize
   
2. **🧠 AI-Enhanced** - Advanced AI-powered processing
   - Derasterize → AI Orientation → Denoise → AI Deblur → Binarize
   
3. **⚡ Quick** - Fast basic processing
   - Orientation → Denoise → Binarize
   
4. **✨ High Quality** - Maximum quality processing
   - Full pipeline with optimal settings

### 📊 Results Display
- **Visual Comparison** - See processed images immediately
- **Step-by-Step Info** - View each processing step
- **Performance Metrics** - Duration for each step
- **Download Results** - One-click download of processed images

---

## 🚀 Quick Start

### 1. Start the Web Application

```bash
cd automated_ocr_pipeline

# Make sure MongoDB is running
docker run -d -p 27017:27017 --name mongo mongo:latest

# Start the web app
./start_webapp.sh
```

### 2. Open in Browser

Visit: **http://localhost:8000**

### 3. Use the Interface

1. **Upload a file** - Drag & drop or click to select
2. **Choose a preset** - Select from quick presets or customize
3. **Click "Start Processing"** - Wait for results
4. **View & Download** - See results and download processed images

---

## 📸 Screenshots

### Main Interface
- Clean, modern design with gradient header
- Intuitive file upload area with drag-and-drop
- Tab-based configuration (Presets vs Custom)
- Visual preset cards with descriptions

### Results View
- Grid layout for multi-page documents
- Image preview with shadow effects
- Detailed processing information
- Step-by-step pipeline breakdown
- Download button for each page

---

## 🔧 Technical Details

### Architecture
```
webapp/
├── index.html    # Main HTML structure
└── app.js        # JavaScript logic & API calls
```

### API Integration
The web app communicates with the FastAPI backend:

```javascript
// Upload file
POST /api/v1/files/upload

// Run preprocessing
POST /api/v1/preprocess/{file_id}
{
  "config": [
    {"step": "orientation", "params": {...}},
    {"step": "denoise", "params": {...}}
  ]
}

// Get results
GET /api/v1/preprocess/{pipeline_id}
```

### Pipeline Presets (Configurable)

Edit `app.js` to customize presets:

```javascript
const PRESETS = {
    'custom-preset': {
        name: 'My Custom Pipeline',
        description: 'Custom processing steps',
        config: [
            {
                step: 'derasterize',
                params: { remove_watermark: 'true' }
            },
            {
                step: 'ai_orientation',
                params: { use_ai: true, device: 'cpu' }
            }
            // Add more steps...
        ]
    }
};
```

---

## 🎨 Customization

### Styling
Edit `index.html` `<style>` section to customize:
- Colors (gradient: `#667eea` to `#764ba2`)
- Layout (responsive grid)
- Animations and transitions
- Card designs

### Presets
Add new presets in `app.js`:

```javascript
'my-preset': {
    name: 'My Preset',
    description: 'Description here',
    config: [
        // Your pipeline steps
    ]
}
```

---

## 🔍 How It Works

### 1. File Upload Flow
```
User selects file → 
FormData created → 
POST /api/v1/files/upload → 
Receive file_id
```

### 2. Processing Flow
```
Select preset → 
Click "Start Processing" → 
POST /api/v1/preprocess/{file_id} with config → 
Receive pipeline_id → 
Poll/GET /api/v1/preprocess/{pipeline_id} → 
Display results
```

### 3. Results Display
```
Parse results JSON → 
For each page:
  - Display processed image
  - Show processing time
  - List applied steps
  - Provide download button
```

---

## 📱 Responsive Design

The web app is fully responsive:
- **Desktop** - Multi-column grid layout
- **Tablet** - Adjusted grid for medium screens
- **Mobile** - Single column, optimized touch targets

---

## 🐛 Troubleshooting

### Web App Not Loading
```bash
# Check if server is running
curl http://localhost:8000/docs

# Restart server
./start_webapp.sh
```

### CORS Issues
The API has CORS enabled for all origins. If you encounter issues:
1. Check `app/main.py` CORS configuration
2. Ensure browser isn't blocking requests
3. Check browser console for errors

### Upload Fails
1. **Check file size** - Large files may take time
2. **Check MongoDB** - Must be running
3. **Check storage directory** - Must have write permissions
4. **Check file format** - Supported: images, PDFs

### Processing Fails
1. **Check API logs** - Terminal running uvicorn
2. **Test with simpler preset** - Try "Quick" preset first
3. **Verify AI dependencies** - If using AI-Enhanced preset
4. **Check error message** - Displayed in red alert box

---

## 🔐 Security Considerations

For production deployment:

1. **File Size Limits**
   ```python
   # In app/main.py
   app.add_middleware(
       ...,
       max_upload_size=10_000_000  # 10MB
   )
   ```

2. **File Type Validation**
   - Currently accepts: images and PDFs
   - Add server-side validation for security

3. **CORS Configuration**
   ```python
   # Restrict origins in production
   allow_origins=["https://yourdomain.com"]
   ```

4. **Rate Limiting**
   - Consider adding rate limiting for production
   - Use libraries like `slowapi`

---

## 🚀 Production Deployment

### Using Nginx + Gunicorn

```bash
# Install gunicorn
pip install gunicorn

# Run with multiple workers
gunicorn app.main:app -w 4 -k uvicorn.workers.UvicornWorker -b 0.0.0.0:8000
```

### Nginx Configuration
```nginx
server {
    listen 80;
    server_name yourdomain.com;

    location / {
        proxy_pass http://localhost:8000;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
    }
}
```

### Docker Deployment
```dockerfile
FROM python:3.9
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

---

## 📊 Performance Tips

### For Large PDFs
- Processing happens page-by-page
- Each page shows in results individually
- Download pages separately or all at once

### For AI Features
- **CPU Mode** - ~5-10s per page
- **GPU Mode** - ~1-2s per page (requires CUDA)
- Consider disabling AI for bulk processing

### Optimization
```javascript
// In app.js, adjust polling interval
await new Promise(resolve => setTimeout(resolve, 2000)); // 2 seconds
```

---

## 🎯 Feature Roadmap

### Planned Features
- [ ] Batch processing (multiple files)
- [ ] Custom pipeline builder (drag & drop steps)
- [ ] Compare before/after images
- [ ] Export pipeline configuration
- [ ] Real-time progress updates (WebSocket)
- [ ] Processing history
- [ ] User accounts and saved presets

---

## 🤝 Contributing

To add new features to the web app:

1. Edit `index.html` for UI changes
2. Edit `app.js` for functionality
3. Test locally with `./start_webapp.sh`
4. Ensure responsive design works
5. Update this README

---

## 📄 License

Part of the OCR Preprocessing API project (MIT License)

---

## 🙏 Acknowledgments

- **FastAPI** - Backend framework
- **Vanilla JS** - No framework dependencies
- **Modern CSS** - Gradients and animations

---

**Enjoy preprocessing! 🎉**

For API documentation, visit: http://localhost:8000/docs
