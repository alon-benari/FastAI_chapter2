from fastai.vision.all import *
import gradio as gr

def is_cat(x): 
    return x[0].isupper()

learn = load_learner('model.pkl')

categories = ('Dog', 'Cat')

def classify_image(img):
    pred, idx, prob = learn.predict(img)
    return dict(zip(categories, map(float, prob)))

image = gr.Image()
label = gr.Label()
examples = ['puppy0.jpg', 'cat0.jpg']

intf = gr.Interface(fn=classify_image, inputs=image, outputs=label, examples=examples)
intf.launch(inline=False)