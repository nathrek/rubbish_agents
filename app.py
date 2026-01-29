import streamlit as st
import numpy as np
import pandas as pd
import random
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Page configuration
st.set_page_config(
    page_title="Litter Accumulation Simulation",
    page_icon="🌳",
    layout="centered",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main {padding: 0rem 1rem;}
    h1 {color: #2d3e1f; font-family: 'Georgia', serif;}
    h2, h3 {color: #3a4a2f;}
    .stMetric {
        background-color: #f9faf8;
        padding: 1rem;
        border-radius: 0.5rem;
        border: 1px solid #d4dfd0;
    }
    </style>
    """, unsafe_allow_html=True)

# Title
st.title("🌳 Litter Accumulation in Public Spaces")
st.markdown("""
**An Agent-Based Simulation**

This interactive simulation was created to explore how individual littering behaviour interacts
 with social and environmental influences. The rules of the simulation were developed based on research,
showing:

* People are more likely to litter in public spaces if there is already litter present in the environment
* People are less likely to litter if they are within visual proximity of a garbage bin
* That 17% of people littered irrespective of existing litter or garbage bins

""")

# ============================================================================
# AGENT CLASS THAT SPAWNS NEW AGENTS AND DEFINES THEIR BEHAVIOUR
# ============================================================================
class Agent:
    def __init__(self, grid_size):
        # Starting number of potential litter items (0-5)
        self.litter_count = abs(int(np.random.normal(2.5, 1)))
        
        # Propensity to litter (0-1)
        self.propensity_to_litter = np.random.random()
        
        # Bin vision distance inversely correlated with litter propensity (1-6 cells)
        self.bin_proximity_radius = int(np.interp(self.propensity_to_litter, [0, 1], [6, 1]))
        
        # Rubbish generation rate (avg 1 item every 50 steps)
        self.rubbish_generation_rate = max(0, np.random.normal(0.02, 0.005))
        
        # Generation counter
        self.rubbish_generation_counter = 0
        
        # Initialize on edge with direction away from edge
        self.x, self.y, self.step_x, self.step_y = self.initialise_on_edge(grid_size)
    
    def initialise_on_edge(self, grid_size):
        """Initialize agent on grid edge with direction moving inward"""
        edge = random.choice([0, 1, 2, 3])
        
        edge_to_coordinates = {
            0: [random.randint(0, grid_size - 1), 0, random.choice([-1,0,1]), 1],               # Top
            1: [random.randint(0, grid_size - 1), grid_size - 1, random.choice([-1,0,1]), -1],  # Bottom
            2: [0, random.randint(0, grid_size - 1), 1, random.choice([-1,0,1])],               # Left
            3: [grid_size - 1, random.randint(0, grid_size - 1), -1, random.choice([-1,0,1])],  # Right
        }
        
        return edge_to_coordinates[edge]
    
    def step(self, x, y, grid, grid_size, garbage_bins, bin_rubbish_counts):
        """Execute one step for this agent"""
        # Generate rubbish over time
        self.rubbish_generation_counter += self.rubbish_generation_rate
        if self.rubbish_generation_counter >= 1:
            self.litter_count += 1
            self.rubbish_generation_counter = 0
        
        # Check if near bin
        bin_nearby = self.near_garbage_bin(x, y, garbage_bins)
        if bin_nearby:
            bin_rubbish_counts[bin_nearby] += self.litter_count
            self.litter_count = 0
        
        # Calculate neighbor rubbish
        rubbish_percentage = self.calculate_neighbour_rubbish(x, y, grid, grid_size)
        
        # Decide whether to litter (threshold 0.83, 50% chance if exceeded)
        if self.litter_count > 0 and self.propensity_to_litter + rubbish_percentage > 0.83:
            if random.random() < 0.5:
                grid[y, x] += 1
                self.litter_count -= 1
    
    @staticmethod
    def calculate_neighbour_rubbish(x, y, grid, grid_size, vision_radius=1):
        """Calculate percentage of neighboring cells with rubbish"""
        neighbours = grid[
            max(0, y-vision_radius):min(grid_size, y+vision_radius+1),
            max(0, x-vision_radius):min(grid_size, x+vision_radius+1)
        ]
        total_cells = (2 * vision_radius + 1) ** 2
        return np.sum(neighbours) / total_cells if np.sum(neighbours) > 0 else 0
    
    def near_garbage_bin(self, x, y, bins):
        """Check if agent is near a bin within their vision distance"""
        for bin_x, bin_y in bins:
            if abs(x - bin_x) <= self.bin_proximity_radius and abs(y - bin_y) <= self.bin_proximity_radius:
                return (bin_x, bin_y)
        return None


# ============================================================================
# SIMULATION CLASS USED TO RUN THE SIMULATION
# ============================================================================
class Simulation:
    def __init__(self, num_agents, grid_size, num_steps, num_garbage_bins, seed=None):
        if seed is not None:
            np.random.seed(seed)
            random.seed(seed)
        
        self.grid_size = grid_size
        self.num_steps = num_steps
        
        # Initialize grid and agents
        self.grid = np.zeros((grid_size, grid_size), dtype=int)
        self.agents = [Agent(grid_size) for _ in range(num_agents)]
        
        # Agent positions
        self.x_positions = [[agent.x] for agent in self.agents]
        self.y_positions = [[agent.y] for agent in self.agents]
        
        # Garbage bins
        self.garbage_bins = self.initialise_garbage_bins(num_garbage_bins)
        self.bin_rubbish_counts = {bin_loc: 0 for bin_loc in self.garbage_bins}
        
        # Accumulators
        self.ground_rubbish_accumulator = []
        self.bin_rubbish_accumulator = []
        self.clumped_rubbish_accumulator = []
        self.agent_rubbish_accumulator = []
        self.grid_history = []
    
    def initialise_garbage_bins(self, num_garbage_bins):
        """Initialize evenly spaced garbage bins with slight jitter"""
        rows = int(np.ceil(np.sqrt(num_garbage_bins)))
        cols = int(np.ceil(num_garbage_bins / rows))
        row_step = self.grid_size // rows
        col_step = self.grid_size // cols
        
        garbage_bins = []
        for i in range(rows):
            for j in range(cols):
                if len(garbage_bins) < num_garbage_bins:
                    bin_x = (i + 1) * row_step - row_step // 2 + random.randint(-3, 3)
                    bin_y = (j + 1) * col_step - col_step // 2 + random.randint(-3, 3)
                    garbage_bins.append((bin_x, bin_y))
        return garbage_bins
    
    def run(self):
        """Run the full simulation"""
        for _ in range(self.num_steps):
            self.execute_single_step()
            self.grid_history.append(np.copy(self.grid))
        
        return (self.ground_rubbish_accumulator,
                self.bin_rubbish_accumulator,
                self.clumped_rubbish_accumulator,
                self.agent_rubbish_accumulator,
                self.grid_history)
    
    def execute_single_step(self):
        """Execute one simulation step"""
        agent_indices = list(range(len(self.agents)))
        random.shuffle(agent_indices)
        
        for i in agent_indices:
            agent = self.agents[i]
            x, y = self.x_positions[i][-1], self.y_positions[i][-1]
            
            # Smooth movement with 90% inertia
            if random.random() < 0.9:
                new_step_x, new_step_y = agent.step_x, agent.step_y
            else:
                new_step_x = random.choice([-1, 0, 1])
                new_step_y = random.choice([-1, 0, 1])
            
            # Boundary check: replace agent if they exit the grid
            if (x + new_step_x >= self.grid_size or x + new_step_x < 0 or 
                y + new_step_y >= self.grid_size or y + new_step_y < 0):
                
                self.agents.pop(i)
                self.x_positions.pop(i)
                self.y_positions.pop(i)
                
                new_agent = Agent(self.grid_size)
                new_x, new_y, new_step_x, new_step_y = new_agent.initialise_on_edge(self.grid_size)
                self.agents.append(new_agent)
                self.x_positions.append([new_x])
                self.y_positions.append([new_y])
                
                continue
            
            # Update positions
            new_x = max(0, min(self.grid_size - 1, x + new_step_x))
            new_y = max(0, min(self.grid_size - 1, y + new_step_y))
            self.x_positions[i].append(new_x)
            self.y_positions[i].append(new_y)
            
            # Agent step
            agent.step(new_x, new_y, self.grid, self.grid_size, self.garbage_bins, self.bin_rubbish_counts)
            
            # Update direction
            agent.step_x, agent.step_y = new_step_x, new_step_y
        
        # Accumulate metrics
        total_ground_rubbish = np.sum(self.grid)
        total_bin_rubbish = sum(self.bin_rubbish_counts.values())
        total_agent_rubbish = sum(agent.litter_count for agent in self.agents)
        clumped_rubbish_fraction = self.calculate_clumped_rubbish()
        
        self.ground_rubbish_accumulator.append(total_ground_rubbish)
        self.bin_rubbish_accumulator.append(total_bin_rubbish)
        self.agent_rubbish_accumulator.append(total_agent_rubbish)
        self.clumped_rubbish_accumulator.append(clumped_rubbish_fraction)
    
    def calculate_clumped_rubbish(self, vision_radius=1):
        """Calculate fraction of litter that has neighboring litter"""
        total_rubbish = 0
        clumped_rubbish = 0
        
        for y in range(self.grid_size):
            for x in range(self.grid_size):
                if self.grid[y, x] > 0:
                    total_rubbish += 1
                    neighbours = self.grid[
                        max(0, y - vision_radius):min(self.grid_size, y + vision_radius + 1),
                        max(0, x - vision_radius):min(self.grid_size, x + vision_radius + 1)]
                    if np.sum(neighbours) > self.grid[y, x]:
                        clumped_rubbish += 1
        
        return clumped_rubbish / total_rubbish if total_rubbish > 0 else 0


# ============================================================================
# STREAMLIT UI
# ============================================================================

# Sidebar controls
with st.sidebar:
    st.header("⚙️ Simulation Parameters")
    
    st.markdown("### Environment Setup")
    grid_size = st.slider(
        "Grid Size", 
        min_value=30, 
        max_value=100, 
        value=60, 
        step=10,
        help="60x60 grid initially designed to represent Hyde Park Perth (600m x 600m)"
    )
    
    num_agents = st.slider(
        "Number of Agents", 
        min_value=10, 
        max_value=150, 
        value=50, 
        step=10,
        help="How many people should be in the park at any one time")
    
    num_bins = st.slider(
        "Number of Bins", 
        min_value=1, 
        max_value=50, 
        value=9,
        help="Diminishing returns above bin density of 1 bin per 100m (10 grid squares)"
    )
    
    num_steps = st.slider(
        "Simulation Steps", 
        min_value=50, 
        max_value=1000, 
        value=800, 
        step=50,
        help="Number of time steps to simulate"
    )
    
    st.markdown("---")
    
    run_simulation = st.button("🚀 Run Simulation", type="primary", use_container_width=True)
    
    st.markdown("---")
    
    with st.expander("ℹ️ About This Model"):
        st.markdown("""
        **Key Model Features:**
        - Agents initialize on grid edges and move inward
        - Each agent has a unique propensity to litter (0-1)
        - Bin vision distance inversely correlates with agent litter propensity
        - 50% chance to litter when individual litter propensity + proportion of cells with litter exceed the 0.83 threshold
        - Based on researching showing a 17% baseline littering behavior

        
        **Research Basis:**
        - Tehan et al. (2017): Existing litter begets more litter
        - Schultz et al. (2013): 70-88% of litter from individuals
        - Finnie (1973): Bin proximity reduces littering
        
        **Visualization:**
        - Bin sizes on heatmap reflect final bin volumes
        - Ground/Bin ratio >1 indicates more litter on ground than in bins
        """)

# Initialize session state
if 'simulation_run' not in st.session_state:
    st.session_state.simulation_run = False

# Run simulation
if run_simulation:
    st.session_state.simulation_run = True
    
    with st.spinner("🔄 Running simulation..."):
        sim = Simulation(num_agents, grid_size, num_steps, num_bins)
        
        # Progress bar
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        for step in range(num_steps):
            if step % 10 == 0:  # Update every 10 steps
                status_text.text(f"Running simulation... Step {step + 1}/{num_steps}")
                progress_bar.progress((step + 1) / num_steps)
            sim.execute_single_step()
            sim.grid_history.append(np.copy(sim.grid))
        
        progress_bar.empty()
        status_text.empty()
    
    # Store results
    st.session_state.sim = sim
    st.session_state.grid = sim.grid
    st.session_state.bin_rubbish_counts = sim.bin_rubbish_counts
    st.session_state.garbage_bins = sim.garbage_bins
    st.session_state.ground_rubbish_accumulator = sim.ground_rubbish_accumulator
    st.session_state.bin_rubbish_accumulator = sim.bin_rubbish_accumulator
    st.session_state.clumped_rubbish_accumulator = sim.clumped_rubbish_accumulator
    st.session_state.agent_rubbish_accumulator = sim.agent_rubbish_accumulator

# Display results
if st.session_state.simulation_run:
    
    st.success("✅ Simulation completed!")
    
    # Summary metrics
    st.markdown("## 📊 Summary Statistics")
    
    col1, col2, col3, col4 = st.columns(4)
    
    total_ground = np.sum(st.session_state.grid)
    total_bins = sum(st.session_state.bin_rubbish_counts.values())
    total_litter = total_ground + total_bins
    final_clumping = st.session_state.clumped_rubbish_accumulator[-1] if st.session_state.clumped_rubbish_accumulator else 0
    
    with col1:
        st.metric("Litter on Ground", f"{int(total_ground):,}")
    
    with col2:
        st.metric("Litter in Bins", f"{int(total_bins):,}")
    
    with col3:
        st.metric("Total Litter", f"{int(total_litter):,}")
    
    with col4:
        st.metric("Clumping Ratio", f"{final_clumping:.1%}",
                 help="Percentage of litter items adjacent to other litter")
    
    # Tabs for visualizations
    tab1, tab2, tab3, tab4 = st.tabs([
        "🗺️ Spatial Distribution", 
        "📈 Trends Over Time", 
        "🗑️ Bin Analysis", 
        "📋 Key Findings"
    ])
    
    with tab1:
        st.markdown("### Litter Distribution Heatmap")
        st.markdown("*Shows concentration of litter across the park. Bins shown in green with volume of contained litter.*")
        
        # Create heatmap
        fig_heatmap = go.Figure(data=go.Heatmap(
            z=st.session_state.grid,
            colorscale='YlOrBr',
            colorbar=dict(title="Litter Items"),
            hoverongaps=False
        ))
        
        # Add bins with sizes based on volume
        bin_x = [bin[0] for bin in st.session_state.garbage_bins]
        bin_y = [bin[1] for bin in st.session_state.garbage_bins]
        bin_volumes = [st.session_state.bin_rubbish_counts.get(bin, 0) for bin in st.session_state.garbage_bins]
        
        # Normalize bin sizes for visualization
        if max(bin_volumes) > 0:
            bin_sizes = [10 + (vol / max(bin_volumes)) * 30 for vol in bin_volumes]
        else:
            bin_sizes = [20] * len(bin_volumes)
        
        fig_heatmap.add_trace(go.Scatter(
            x=bin_x,
            y=bin_y,
            mode='markers+text',
            marker=dict(
                size=bin_sizes,
                color='green',
                symbol='circle',
                line=dict(color='darkgreen', width=2),
                opacity=0.8
            ),
            text=[str(int(vol)) for vol in bin_volumes],
            textposition="middle center",
            textfont=dict(color='white', size=10, family='Arial Black'),
            name='Garbage Bins',
            hovertemplate='Bin at (%{x}, %{y})<br>Volume: %{text} items<extra></extra>'
        ))
        
        fig_heatmap.update_layout(
            title="Final Litter Distribution",
            xaxis_title="X Position (10m per cell)",
            yaxis_title="Y Position (10m per cell)",
            height=600
        )
        
        st.plotly_chart(fig_heatmap, use_container_width=True)
        
        # Insights
        st.markdown("#### 🔍 Spatial Insights")
        col1, col2 = st.columns(2)
        
        with col1:
            max_litter = np.max(st.session_state.grid)
            max_loc = np.unravel_index(np.argmax(st.session_state.grid), st.session_state.grid.shape)
            st.info(f"**Hotspot:** {max_litter} items at ({max_loc[1]}, {max_loc[0]})")
        
        with col2:
            cells_with_litter = np.sum(st.session_state.grid > 0)
            coverage = (cells_with_litter / (grid_size * grid_size)) * 100
            st.info(f"**Coverage:** {coverage:.1f}% of park has litter")
    
    with tab2:
        st.markdown("### Litter Accumulation Over Time")
        
        steps = list(range(len(st.session_state.ground_rubbish_accumulator)))
        
        # Create subplots with 3 rows
        fig_time = make_subplots(
            rows=3, cols=1,
            subplot_titles=("Litter Location Over Time", "Clumping Behavior", "Ground vs Bin Ratio"),
            vertical_spacing=0.10,
            row_heights=[0.45, 0.275, 0.275]
        )
        
        # Top plot - Litter distribution
        fig_time.add_trace(
            go.Scatter(x=steps, y=st.session_state.ground_rubbish_accumulator,
                      name="On Ground", line=dict(color='#8b4513', width=2),
                      fill='tozeroy', fillcolor='rgba(139, 69, 19, 0.3)'),
            row=1, col=1
        )
        
        fig_time.add_trace(
            go.Scatter(x=steps, y=st.session_state.bin_rubbish_accumulator,
                      name="In Bins", line=dict(color='#2d5016', width=2),
                      fill='tozeroy', fillcolor='rgba(45, 80, 22, 0.3)'),
            row=1, col=1
        )
        
        fig_time.add_trace(
            go.Scatter(x=steps, y=st.session_state.agent_rubbish_accumulator,
                      name="Held by Agents", line=dict(color='#ff6b6b', width=2, dash='dot')),
            row=1, col=1
        )
        
        # Middle plot - Clumping
        fig_time.add_trace(
            go.Scatter(x=steps, y=st.session_state.clumped_rubbish_accumulator,
                      name="Clumping Ratio", line=dict(color='#4a5f3d', width=2),
                      fill='tozeroy', fillcolor='rgba(74, 95, 61, 0.3)',
                      showlegend=False),
            row=2, col=1
        )
        
        # Bottom plot - Ground to Bin Ratio
        ground_arr = np.array(st.session_state.ground_rubbish_accumulator)
        bin_arr = np.array(st.session_state.bin_rubbish_accumulator)
        ratio = np.divide(ground_arr, bin_arr, out=np.zeros_like(ground_arr, dtype=float), where=bin_arr!=0)
        
        fig_time.add_trace(
            go.Scatter(x=steps, y=ratio,
                      name="Ground/Bin Ratio", line=dict(color='#8b4513', width=2),
                      showlegend=False),
            row=3, col=1
        )
        
        # Add horizontal line at y=1 for reference
        fig_time.add_hline(y=1, line_dash="dash", line_color="gray", opacity=0.5, row=3, col=1)
        
        # Update axes
        fig_time.update_xaxes(title_text="Time Steps", row=3, col=1)
        fig_time.update_yaxes(title_text="Litter Count", row=1, col=1)
        fig_time.update_yaxes(title_text="Clumping Ratio", range=[0, 1], row=2, col=1)
        fig_time.update_yaxes(title_text="Ratio (Ground/Bin)", row=3, col=1)
        
        fig_time.update_layout(height=900, hovermode='x unified', showlegend=True)
        
        st.plotly_chart(fig_time, use_container_width=True)
        
        # Analysis
        st.markdown("#### 📊 Trend Analysis")
        col1, col2 = st.columns(2)
        
        with col1:
            final_ground = st.session_state.ground_rubbish_accumulator[-1] if st.session_state.ground_rubbish_accumulator else 0
            final_bins = st.session_state.bin_rubbish_accumulator[-1] if st.session_state.bin_rubbish_accumulator else 0
            final_total = final_ground + final_bins
            bin_pct = (final_bins / final_total * 100) if final_total > 0 else 0
            st.info(f"**Bin Usage:** {bin_pct:.1f}% ended in bins")
        
        with col2:
            # Find inflection point where ground exceeds bins over 15 step moving average
            window = 15
            ground = np.array(st.session_state.ground_rubbish_accumulator)
            bins = np.array(st.session_state.bin_rubbish_accumulator)
            ground_ma = np.convolve(ground, np.ones(window)/window, mode='valid')
            bins_ma = np.convolve(bins, np.ones(window)/window, mode='valid')
            inflection = np.where(ground_ma > bins_ma)[0]
            if len(inflection) > 0:
                st.info(f"**Tipping Point:** Step {inflection[0]} (ground > bins)")
            else:
                st.info("**Tipping Point:** Not reached")
    
    with tab3:
        st.markdown("### Garbage Bin Analysis")
        
        bin_data = []
        for (x, y), count in st.session_state.bin_rubbish_counts.items():
            bin_data.append({'Location': f'({x}, {y})', 'X': x, 'Y': y, 'Litter Count': count})
        
        bin_df = pd.DataFrame(bin_data).sort_values('Litter Count', ascending=False)
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            fig_bins = go.Figure(data=[
                go.Bar(x=bin_df['Location'], y=bin_df['Litter Count'],
                      marker_color='#2d5016', text=bin_df['Litter Count'],
                      textposition='auto')
            ])
            
            fig_bins.update_layout(
                title="Litter Count by Bin Location",
                xaxis_title="Bin Location",
                yaxis_title="Litter Count",
                height=400
            )
            
            st.plotly_chart(fig_bins, use_container_width=True)

            avg = bin_df['Litter Count'].mean()
            max_bin = bin_df['Litter Count'].max()
            min_bin = bin_df['Litter Count'].min()
            
            st.markdown(f"""
            **Average:** {avg:.0f} items per bin  
            **Most used:** {max_bin:.0f} items  
            **Least used:** {min_bin:.0f} items
            """)
        
        with col2:
            st.markdown("#### Bin Statistics")
            st.dataframe(
                bin_df[['Location', 'Litter Count']].style.format({'Litter Count': '{:,.0f}'}),
                hide_index=True,
                use_container_width=True
            )
            

                        
            st.info("💡 **Insight:** Edge bins are used more than inner bins as agents typically dispose of initial litter before moving inward.")
    
    with tab4:
        st.markdown("### Key Findings from the Simulation")
        
        st.markdown("""
               
        **1. Social Influence Creates Cascading Effect**
        - Initially, most agents use bins (environmentally conscious behavior)
        - As high-propensity litterbugs drop litter, it influences mid-propensity agents
        - Eventually, even low-propensity agents litter when surrounded by enough litter
        
        **2. Bin Placement Strategy**
        - Bins on perimeter are most effective (agents dispose before learning bad behavior)
        - Diminishing returns after bin density of approximately (1 per 120m in real-world terms [12 grid cells])
        - Dense bin coverage doesn't eliminate littering completely
        
        **3. Clumping Behavior**
        - Litter increasingly clusters over time (reaching ~90% clumped)
        - Concentrated at edges where agents enter/exit
        - Validates Tehan et al. (2017): "beacons of litter" attract more littering
        
        **4. Cleaning Implications**
        - Frequent small cleanups > infrequent large cleanups
        - Early intervention maintains social norms against littering
        - Prevent cascading litter effect from reaching the tipping point
        
        
        #### 📈 Parameter Impacts
        """)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("""
            **Agent Count:**
            - More agents = faster tipping point
            - Crowded spaces become exponentially dirtier
            - Too few agents prevents emergent behavior
            """)
        
        with col2:
            st.markdown("""
            **Bin Density:**
            - Non-linear relationship with litter
            - Optimal: ~1 bin per 120m
            - Beyond this: minimal additional benefit
            """)
        
        st.markdown("""
        #### 🎯 Practical Applications
        
        Organizations managing public spaces can use these insights to:
        - **Optimize bin placement** (focus on edges/entrances/high traffic)
        - **Set cleaning schedules** (frequent light cleaning preferred)
        - **Estimate bin requirements** (based on visitor numbers and space size)
        - **Understand crowding effects** (expect exponential litter in busy periods)
        """)

else:
    # Instructions
    st.info("👈 Configure parameters in the sidebar and click **Run Simulation** to begin!")
    
    st.markdown("""
    ## About This Simulation
      
    ### Agent Behavior
    
    **Initialization:**
    - Agents spawn on grid edges with 0-5 initial litter items
    - Each has unique propensity to litter (0-1)
    - Bin vision distance inversely correlates with litter propensity (1-6 cells) to approximate agents are inherently more vs. less environmentally conscious
    - Agents move inward with 90% directional inertia (smooth, purposeful paths)
    
    **Decision Making:**
    - Generate rubbish at rate ~0.02/step (1 item every 50 steps)
    - Dispose all litter when within vision of bin
    - Litter decision: `propensity + neighbor_litter_% > 0.83`
    - 50% chance to actually drop when threshold exceeded (prevents consecutive drops)
    
    **Movement:**
    - 90% chance to maintain direction each step
    - Exit at boundaries → replaced by new agent at random edge
    - Agents can see neighboring 3×3 cells (9 total)
    
    ### Research Basis
    
    The 0.83 threshold is calibrated to Tehan et al. (2017), who found that 17% of people litter 
    even when no litter is present. This gives us the baseline:
    - With no environmental influence (neighbor_litter_% = 0), only agents with propensity > 0.83 litter
    - As litter accumulates, the environmental influence increases, pushing more agents over threshold
     
    ### Emergent Phenomena
    
    - **Cascading social influence**: High-propensity agents trigger mid-propensity, which trigger low-propensity
    - **Tipping point**: Ground litter eventually exceeds bin litter, even with well-placed bins
    - **Litter clumping**: Self-reinforcing accumulation in high-traffic areas
    - **Edge concentration**: Litter clusters where agents enter (disposal opportunity before social influence)
    """)

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: left; color: #5a6c4d; padding: 20px;'>
    <p><strong><center>Litter Accumulation in Public Spaces</center></strong></p>
    <p style='font-size: 0.9em;'>Built upon initial code by <a href="https://www.linkedin.com/in/nathanreedau/">Nate Reed</a> & <a href="https://www.linkedin.com/in/ben-marshall-298346267/">Ben Marshall</a> in October 2024. Read the full paper <a href="https://github.com/nathrek/rubbish_agents/blob/main/CITS4403_35.pdf">here</a></p>
    <p style='font-size: 0.85em;'>Based on the following papers:
    <ul style='font-size: 0.85em;'>
            <li>Tehan et. al. <a href="https://www.researchgate.net/publication/341071504_Beacons_of_litter_A_social_experiment_to_understand_how_the_presence_of_certain_littered_items_influences_rates_of_littering">Beacons of litter</a> (2017)</li>
            <li>Schultz et. al. <a href="https://www.researchgate.net/publication/258132630_Littering_in_Context_Personal_and_Environmental_Predictors_of_Littering_Behavior">Littering in Context - Personal and Environmental Predictors of Littering Behavior</a> (2013)</li>
            <li>Finnie, William <a href="https://www.researchgate.net/publication/232521952_Field_Experiments_in_Litter_Control">Field Experiments in Litter Control</a> (1973)</li>
    </ul>
    </p> 
</div>
""", unsafe_allow_html=True)
