from pathlib import Path
from PIL import Image, ImageDraw

root = Path(__file__).resolve().parents[1]
size = 1024
image = Image.new('RGBA', (size, size))
mask = Image.new('L', (size, size))
ImageDraw.Draw(mask).rounded_rectangle((32,32,992,992),radius=232,fill=255)
draw = ImageDraw.Draw(image)
for y in range(size):
    t = y/size
    draw.line((0,y,size,y),fill=(int(96*(1-t)+18*t),int(180*(1-t)+98*t),int(255*(1-t)+223*t),255))
image.putalpha(mask)
draw = ImageDraw.Draw(image)
draw.polygon([(512,168),(600,223),(776,280),(776,492),(740,626),(650,740),(512,828),(374,740),(284,626),(248,492),(248,280),(424,223)],fill='#ecf6ff')
draw.line([(384,488),(472,576),(644,388)],fill='#287ce7',width=60,joint='curve')
for x,y in [(384,488),(472,576),(644,388)]:draw.ellipse((x-30,y-30,x+30,y+30),fill='#287ce7')
draw.ellipse((600,600,880,880),fill='#ffffff')
draw.ellipse((620,620,860,860),fill='#dcf7ea')
draw.line([(688,752),(724,788),(792,708)],fill='#279d70',width=28,joint='curve')
assets=root/'assets'
assets.mkdir(exist_ok=True)
image.resize((256,256),Image.Resampling.LANCZOS).save(assets/'icon.png')
image.save(assets/'icon.ico',sizes=[(16,16),(24,24),(32,32),(48,48),(64,64),(128,128),(256,256)])
