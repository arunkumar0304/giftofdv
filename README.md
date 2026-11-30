
# ✨ Living ASCII Portrait

An interactive, animated ASCII portrait built using HTML, CSS, and JavaScript. It transforms a portrait into a living digital artwork using ASCII characters, cinematic animations, and interactive visual effects.

This project brings a static portrait to life with flowing hair, animated eyes, cursor interactions, and a cinematic zoom effect.

## 🌌 Features

- **ASCII Portrait Rendering** – Converts a portrait into an interactive ASCII character composition.
- **Cinematic Reveal** – Characters gradually appear to reveal the complete portrait.
- **Smooth Face Zoom** – A cinematic camera movement brings the face into focus.
- **Animated Hair** – Flowing hair strands create a subtle sense of movement.
- **Eye Animation** – Animated eyes with blinking and cursor-based gaze interactions.
- **Mouse Interaction** – Cursor movement influences the portrait with displacement and ripple effects.
- **Breathing Effect** – Subtle motion gives the portrait a living appearance.
- **Glow and Shimmer** – Delicate visual effects add depth to the ASCII artwork.
- **Responsive Design** – Canvas adjusts to different screen sizes.

## 🛠️ Tech Stack

- HTML5
- CSS3
- JavaScript
- HTML Canvas API
- Python (optional, for generating ASCII portrait data)
- Pillow and NumPy (Python dependencies for portrait generation)

## 📁 Project Structure

```text
Living-ASCII-Portrait/
│
├── index.html
├── styles.css
├── portrait-data.js
├── wallpaper.js
├── build_portrait_data.py
└── README.md
```

### File Description

| File | Description |
|---|---|
| `index.html` | Main HTML structure and canvas element |
| `styles.css` | Full-screen layout and styling |
| `portrait-data.js` | Generated ASCII portrait data |
| `wallpaper.js` | Animation engine, rendering, and interactions |
| `build_portrait_data.py` | Python script for generating portrait data |

## 🚀 Getting Started

Follow these steps to run the project locally.

### 1. Clone the Repository

```bash
git clone YOUR_REPOSITORY_URL
```

### 2. Open the Project

- Open Visual Studio Code.
- Select **File → Open Folder**.
- Choose the downloaded project folder.

### 3. Install Live Server

If you haven't already:

- Open the Extensions section in VS Code.
- Search for **Live Server**.
- Install the extension.

### 4. Run the Project

- Open `index.html`.
- Right-click inside the editor.
- Select **Open with Live Server**.

Your project will automatically open in your default browser.

That's it! Your Living ASCII Portrait is ready to run. ✨

## ⚙️ Regenerating the ASCII Portrait (Optional)

The project includes a Python script that generates the portrait data used by the JavaScript animation.

If you want to generate new portrait data, install the required dependencies:

```bash
python3 -m pip install Pillow numpy
```

Before running the script, update the image and output paths inside `build_portrait_data.py` to match your system.

Then run:

```bash
python3 build_portrait_data.py
```

This generates the updated `portrait-data.js` file.

**Note:** Python is only required for regenerating portrait data. You don't need it to run the existing project through Live Server.

## 🎨 How It Works

1. A portrait is processed into a grid of ASCII characters.
2. The generated data stores character positions, brightness, and portrait-region information.
3. JavaScript renders the characters on an HTML Canvas.
4. Animation effects control the portrait reveal, camera movement, hair motion, and eye interactions.
5. Mouse movement adds another layer of interactivity.

## 💡 Highlights

This project explores how code can transform a static image into an interactive digital experience.

Instead of simply displaying an image, it uses ASCII characters, animation, and real-time interactions to create something that feels alive.

**Built with code, creativity, and a little bit of imagination.**

## 📜 License

No license has been specified for this project yet.
