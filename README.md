# 🌳 Park Litter Simulation - Streamlit App

An interactive agent-based model demonstrating how individual littering behavior and social influence combine to create patterns of litter accumulation in public spaces. This code builds on an assignment I completed in conjunction with [Ben Marshall](https://www.linkedin.com/in/ben-marshall-298346267) for CITS4403 "Computational Modelling".

The initial idea for this project came from a series of articles exploring littering behaviours and evidence that people are more likely to litter in public spaces which already contain visible litter on the ground.

* [Beacon's of Litter](https://www.researchgate.net/publication/341071504_Beacons_of_litter_A_social_experiment_to_understand_how_the_presence_of_certain_littered_items_influences_rates_of_littering)
* [Littering in Context Personal and Environmental Predictors of Littering Behavior](https://www.researchgate.net/publication/258132630_Littering_in_Context_Personal_and_Environmental_Predictors_of_Littering_Behavior)
* [Field Experiments in Litter Control](https://www.researchgate.net/publication/232521952_Field_Experiments_in_Litter_Control)

Through this agent based model we were interested to see the effect of "litter-bugs" (people who always litter and don't use a rubbish bin) on the behaviour of other agents who typically don't litter.

## 🚀 Quick Start

### Run Locally

1. **Install dependencies:**
```bash
pip install -r requirements.txt
```

2. **Run the app:**
```bash
streamlit run app.py
```

3. **In a web browser** go to `http://localhost:8501`

### Also available via Streamlit Cloud

Go to [littersimulation.streamlit.app](https://littersimulation.streamlit.app)

## 🎯 Interactive Controls
- Adjust grid size, number of agents, and garbage bins
- Run simulations with different time lengths to see how long it takes for emergent behaviour to occur (or if the tipping point is never reached)

**Happy Simulating! 🌳**
