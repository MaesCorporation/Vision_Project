<h1 align="center">Vision Project</h1>

<p align="center">
  <b>Real-time detection of people, vehicles and human behaviour,<br>
  in any webcam, video file or YouTube link.</b>
</p>

<p align="center">
  <img src="docs/demo.gif" alt="Shoppers tracked in a store, with a zone, a counting line and a loitering alert">
</p>

## The story

Vision Project began as a university project, in the second year of my Master's degree in statistics
and data. I wanted to experiment with facial recognition and with AI that detects human behaviour.
It started as a single Python script.

I have now improved and optimised it to share it with the community. It runs more than twice as fast,
has its own interface, and works on any video you give it. Try it, take it apart, build on it.

## What it does

- **Follows** people, vehicles and bags, each with its own number
- **Alerts** on falls, running, chasing, panic, loitering, abandoned bags and abnormal speeds
- **Counts** who crosses a line, and watches the zones you draw
- **Estimates** speed in km/h and, if you turn it on, age, gender and emotion
- **Exports** the annotated video and the list of events

Everything is analysed on your own computer.

## Install

You need [Git](https://git-scm.com/downloads) and [Python](https://www.python.org/downloads/) 3.11 to 3.13.

```
git clone https://github.com/MaesCorporation/Vision_Project.git
cd Vision_Project
pip install ".[all]"
```

The AI models are downloaded the first time they are needed.

## Use it in your browser

```
python -m vision_project ui
```

Paste a link, open a file or use your webcam.

![The interface: the video, and one row of controls](docs/interface.png)

## Use it from the command line

```
python -m vision_project run --source "https://www.youtube.com/watch?v=..."
python -m vision_project run --source video.mp4 --save
python -m vision_project run --source webcam --face-attributes
```

Press `q` to quit. Add `--help` to see every option.

## Disclaimer and privacy

**This is an educational project.** It is provided as is, without any warranty. You alone are
responsible for how you use it and for following the law where you are. The author accepts no
liability for that use, to the extent the law allows.

- **Reliability.** Alerts, speeds, ages, genders and emotions are estimates, and can be wrong. Never
  rely on them alone for safety or to judge someone.
- **Identity.** This version does not identify anyone and stores no face data.
- **GDPR.** Images of identifiable people are personal data. Outside purely private use, you need a
  legal basis, must inform the people filmed, and must limit how long you keep the data.
- **EU AI Act.** Inferring emotions at work or in education is prohibited, except for medical or
  safety reasons. Other uses of emotion, age or gender estimation may carry legal duties.

## License and credits

[AGPL-3.0](LICENSE). Built with [Ultralytics YOLO26](https://github.com/ultralytics/ultralytics),
[supervision](https://github.com/roboflow/supervision),
[YuNet](https://huggingface.co/opencv/face_detection_yunet) and
[Open Model Zoo](https://github.com/openvinotoolkit/open_model_zoo).
Demo clips by [Intel](https://github.com/intel-iot-devkit/sample-videos), CC BY 4.0, annotated here.
