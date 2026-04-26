import matplotlib.pyplot as plt

def save_image(image, filename, cmap='viridis'):
    plt.imsave(filename, image, cmap=cmap)

def show_results(ndvi, ndwi, classified):
    plt.figure(figsize=(12, 4))

    plt.subplot(1, 3, 1)
    plt.title("NDVI")
    plt.imshow(ndvi, cmap='RdYlGn')
    plt.colorbar()

    plt.subplot(1, 3, 2)
    plt.title("NDWI")
    plt.imshow(ndwi, cmap='Blues')
    plt.colorbar()

    plt.subplot(1, 3, 3)
    plt.title("Classification")
    plt.imshow(classified, cmap='viridis', vmin=0, vmax=2)
    plt.colorbar()

    plt.tight_layout()
    plt.show()