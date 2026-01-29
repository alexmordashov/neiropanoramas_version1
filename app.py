import os
from flask import Flask, render_template, request, jsonify, send_file
import random
from PIL import Image, ImageDraw
import io
import tensorflow as tf
import math
import urllib.request
from PIL import Image

app = Flask(__name__)
app.config['SECRET_KEY'] = 'ваш-секретный-ключ'
app.config['OUTPUT_FOLDER'] = 'static/output_images'
app.config['INPUT_FOLDER'] = 'static/input_images'

if not os.path.exists(app.config['OUTPUT_FOLDER']):
    os.makedirs(app.config['OUTPUT_FOLDER'])
if not os.path.exists(app.config['INPUT_FOLDER']):
    os.makedirs(app.config['INPUT_FOLDER'])


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/map')
def map_page():
    return render_template('map.html')


@app.route('/generate', methods=['GET', 'POST'])
def generate():
    image_url = None
    coords = None

    if request.method == 'POST':
        try:
            lat = float(request.form.get('latitude'))
            lon = float(request.form.get('longitude'))
            coords = f"{lat}, {lon}"
            image_url = generate_panorama_image(lat, lon)

        except ValueError:
            image_url = None

    return render_template('generate.html', image_url=image_url, coords=coords)


@app.route('/api/generate', methods=['POST'])
def api_generate():
    try:
        data = request.json
        lat = float(data.get('latitude'))
        lon = float(data.get('longitude'))
        image_url = generate_panorama_image(lat, lon)

        return jsonify({
            'success': True,
            'image_url': image_url,
            'coordinates': f"{lat}, {lon}"
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})


def generate_images(model, test_input, tar, filepath):
    prediction = model(test_input, training=True)
    print(prediction[0])
    tf.keras.utils.save_img(filepath, prediction[0], data_format=None, file_format=None, scale=True)


def load_image_test(image_file):
    input_image, real_image = load(image_file)
    input_image, real_image = resize(input_image, real_image,
                                     256, 256)
    input_image, real_image = normalize(input_image, real_image)
    return input_image, real_image


def normalize(input_image, real_image):
    input_image = (input_image / 127.5) - 1
    real_image = (real_image / 127.5) - 1
    return input_image, real_image


def resize(input_image, real_image, height, width):
    input_image = tf.image.resize(input_image, [height, width],
                                  method=tf.image.ResizeMethod.NEAREST_NEIGHBOR)
    real_image = tf.image.resize(real_image, [height, width],
                                 method=tf.image.ResizeMethod.NEAREST_NEIGHBOR)
    return input_image, real_image


def load(image_file):
    image = tf.io.read_file(image_file)
    image = tf.io.decode_jpeg(image)
    w = tf.shape(image)[1]
    w = w // 2
    input_image = image[:, w:, :]
    real_image = image[:, :w, :]
    input_image = tf.cast(input_image, tf.float32)
    real_image = tf.cast(real_image, tf.float32)

    return input_image, real_image


def download_image(url, file_path):
    urllib.request.urlretrieve(url, file_path)
    '''try:
        urllib.request.urlretrieve(url, file_path)
        print(f"Изображение сохранено в: {file_path}")
    except Exception as e:
        print(f"Ошибка загрузки: {e}")'''


def coordinates(lat, lon, zoom):
    lat_rad = math.radians(lat)
    n = 1 << zoom
    return int((lon + 180.0) / 360.0 * n), int((1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n), zoom


def new_image(filepath):
    original_image = Image.open(filepath)
    n_image = Image.new('RGB', (512, 256))
    for x in range(256):
        for y in range(256):
            n_image.putpixel((x, y), (128, 128, 128))
    n_image.paste(original_image, (256, 0))
    n_image.save(filepath)


def generate_panorama_image(lat, lon):
    x, y, z = coordinates(lat, lon, 16)
    input_filepath = os.path.join(app.config['INPUT_FOLDER'], 'input_satellite.jpg')
    download_image(f'https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
                   input_filepath)
    new_image(input_filepath)
    output_filepath = os.path.join(app.config['OUTPUT_FOLDER'], 'output_pano.jpg')
    generator = tf.keras.models.load_model('pix2pix_generator.keras', compile=False)
    test_dataset = tf.data.Dataset.list_files(f'{app.config["INPUT_FOLDER"]}/*.jpg')
    test_dataset = test_dataset.map(load_image_test)
    test_dataset = test_dataset.batch(1)

    for example_input, example_target in test_dataset.take(1):
        generate_images(generator, example_input, example_target, output_filepath)
    return output_filepath


'''def generate_panorama_image(lat, lon, width=800, height=400):
    img = Image.new('RGB', (width, height), color='white')
    draw = ImageDraw.Draw(img)
    for y in range(height // 2):
        blue_value = 135 + int(120 * (1 - y / (height / 2)))
        draw.line([(0, y), (width, y)], fill=(50, 100, blue_value))
    draw.rectangle([(0, height // 2), (width, height)], fill=(34, 139, 34))
    draw.text((10, 10), f"Панорама", fill=(255, 255, 255), size=20)
    draw.text((10, height - 30), f"Координаты: {lat:.6f}, {lon:.6f}", fill=(255, 255, 255))
    for i in range(5):
        x = random.randint(0, width)
        y = random.randint(10, height // 3)
        size = random.randint(20, 50)
        draw.ellipse([(x, y), (x + size, y + size // 2)], fill=(255, 255, 255), outline=(200, 200, 200))
    for i in range(10):
        x = random.randint(0, width)
        tree_height = random.randint(20, 40)
        tree_width = random.randint(10, 20)
        draw.rectangle([(x, height // 2), (x + tree_width, height // 2 + tree_height)],
                       fill=(139, 69, 19))
        draw.ellipse([(x - 10, height // 2 - 15), (x + tree_width + 10, height // 2 + 5)],
                     fill=(0, 100, 0))
    filename = f"panorama_{lat:.6f}_{lon:.6f}.png"
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    img.save(filepath)

    return f"/static/generated/{filename}"'''

if __name__ == '__main__':
    app.run(debug=True, port=5000)
