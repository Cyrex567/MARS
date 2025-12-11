from PIL import Image
from rich.console import Console
from rich.text import Text

# Configuration
LOGO_PATH = "/mars_logo.png" # Make sure this matches where you saved it
WIDTH = 80  # Adjust this to make the logo bigger/smaller

def print_mars_logo():
    console = Console()
    
    try:
        img = Image.open(LOGO_PATH)
    except FileNotFoundError:
        console.print("[bold red]Error: mars_logo.png not found. check the path![/]")
        return

    # 1. Resize image to fit terminal
    # We maintain aspect ratio. 0.55 corrects for the fact that terminal 
    # characters are taller than they are wide.
    w_percent = (WIDTH / float(img.size[0]))
    h_size = int((float(img.size[1]) * float(w_percent)) * 0.55)
    img = img.resize((WIDTH, h_size), Image.Resampling.NEAREST)
    img = img.convert("RGB")

    # 2. Print the MARS Logo (The Graphic Part)
    # We treat the image as lines of text
    for y in range(h_size):
        line = Text()
        for x in range(WIDTH):
            r, g, b = img.getpixel((x, y))
            
            # 3. White Background Removal
            # If a pixel is very bright (white), print a space (transparent)
            # Otherwise, print a solid block in the blue color
            if r > 240 and g > 240 and b > 240:
                line.append(" ")
            else:
                # Use the Full Block character to mimic pixel art
                color = f"#{r:02x}{g:02x}{b:02x}"
                line.append("█", style=color)
        
        console.print(line)

    # 4. Print the subtitle as real text so it is readable
    # We use 'justify=center' to align it with the logo roughly
    subtitle = Text("MEDICAL AUTONOMOUS ROBOTIC SYSTEM")
    subtitle.stylize("bold white")
    # We add some padding to the left to center it under the logo
    padding = " " * (WIDTH // 2 - len(subtitle)//2) 
    console.print(padding + subtitle.plain)
    console.print("\n")

if __name__ == "__main__":
    print_mars_logo()