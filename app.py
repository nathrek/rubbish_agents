import streamlit as st
import numpy as np
import pandas as pd
import random
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Page configuration
st.set_page_config(
    page_title="Park Litter Simulation",
    page_icon="🌳",
    layout="centered",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .main {
        padding: 0rem 1rem;
    }
    h1 {
        color: #2d3e1f;
        font-family: 'Georgia', serif;
    }
    h2, h3 {
        color: #3a4a2f;
    }
    .stMetric {
        background-color: #f9faf8;
        padding: 1rem;
        border-radius: 0.5rem;
        border: 1px solid #d4dfd0;
    }
    </style>
    """, unsafe_allow_html=True)

# Title and description
st.title("🌳 Park Litter Simulation")
st.markdown("""
*An agent-based model demonstrating how individual littering behavior and social influence 
combine to create patterns of litter accumulation in public spaces.*
""")

# Agent class
class Agent:
    def __init__(self):
        # Starting number of potential litter items agent holds
        self.litter_count = abs(int(np.random.normal(2.5, 1)))
        
        # Generates a propensity to litter between 0 and 1
        self.propensity_to_litter = np.random.random()
        
        # Agents generate a very small amount of rubbish per-step
        self.rubbish_generation_rate = max(0, np.random.normal(0.025, 0.001))
        
        # All agents start off with 0 generated rubbish
        self.rubbish_generation_counter = 0
        
        # Initialize agent's direction (smooth movement tracking)
        self.step_x = random.choice([-1, 1])
        self.step_y = random.choice([-1, 1])


# Function to calculate the percentage of neighbouring squares with rubbish
def calculate_neighbour_rubbish(x, y, grid, grid_size, vision_radius=1):
    """Calculate the percentage of neighboring squares with rubbish"""
    neighbours = grid[
        max(0, y-vision_radius):min(grid_size, y+vision_radius+1),
        max(0, x-vision_radius):min(grid_size, x+vision_radius+1)
    ]
    
    # Fixed vision_radius-cell grid
    total_cells = (2 * vision_radius + 1) ** 2
    
    if np.sum(neighbours) > 0:
        return np.sum(neighbours) / total_cells
    return 0

# Function to calculate clumped rubbish ratio
def calculate_clumped_rubbish(grid, grid_size, vision_radius=1):
    """Calculate the fraction of rubbish that is clumped (neighboring other rubbish)"""
    total_rubbish = 0
    clumped_rubbish = 0
    
    for y in range(grid_size):
        for x in range(grid_size):
            if grid[y, x] > 0:
                total_rubbish += 1
                neighbours = grid[
                    max(0, y - vision_radius):min(grid_size, y + vision_radius + 1),
                    max(0, x - vision_radius):min(grid_size, x + vision_radius + 1)
                ]
                if np.sum(neighbours) > grid[y, x]:
                    clumped_rubbish += 1
    
    if total_rubbish == 0:
        return 0
    return clumped_rubbish / total_rubbish

# Function to determine if an agent is near a garbage bin
def near_garbage_bin(x, y, bins, bin_proximity_radius=5):
    for bin_x, bin_y in bins:
        if abs(x - bin_x) <= bin_proximity_radius and abs(y - bin_y) <= bin_proximity_radius:
            return (bin_x, bin_y)
    return None


def agent_step(agent, x, y, grid, grid_size, garbage_bins, bin_rubbish_counts, litter_multiplier):
    """Update agent movement, litter generation, and dropping behavior"""
    # Increment rubbish generation counter
    # If it reaches 1, generate a new litter item in their hand
    agent.rubbish_generation_counter += agent.rubbish_generation_rate
    if agent.rubbish_generation_counter >= 1:
        agent.litter_count += 1
        agent.rubbish_generation_counter = 0
    
    # Check if agent is near a garbage bin
    # If so, deposit all litter into the bin
    bin_nearby = near_garbage_bin(x, y, garbage_bins)
    if bin_nearby:
        bin_rubbish_counts[bin_nearby] += agent.litter_count
        agent.litter_count = 0
    
    # Calculate percentage of neighbouring squares with rubbish
    rubbish_percentage = calculate_neighbour_rubbish(x, y, grid, grid_size)
    
    # Decide whether to drop litter based on propensity and surrounding rubbish
    # Higher surrounding rubbish increases likelihood to litter
    if agent.litter_count > 0 and agent.propensity_to_litter + (rubbish_percentage * litter_multiplier) > 0.83:
        grid[y, x] += 1
        agent.litter_count -= 1


def execute_single_step(agents, x_positions, y_positions, grid_size, garbage_bins, 
                       bin_rubbish_counts, grid, litter_multiplier):
    """Perform one step for each agent in a random order"""
    agent_indices = list(range(len(agents)))
    random.shuffle(agent_indices)
    
    for i in agent_indices:
        agent = agents[i]
        x, y = x_positions[i][-1], y_positions[i][-1]
        
        # Smooth movement with inertia
        # Agents typically continue in the same direction but will change approx 10% of the time
        if random.random() < 0.9:
            new_step_x, new_step_y = agent.step_x, agent.step_y
        else:
            new_step_x = random.choice([-1, 1])
            new_step_y = random.choice([-1, 1])
        
        # Boundary check: Remove agent if they move out of bounds (i.e. leave the park)
        if (x + new_step_x >= grid_size or x + new_step_x < 0 or 
            y + new_step_y >= grid_size or y + new_step_y < 0):
            new_agent = Agent()
            agents[i] = new_agent
            new_x = random.randint(0, grid_size - 1)
            new_y = random.randint(0, grid_size - 1)
            x_positions[i] = [new_x]
            y_positions[i] = [new_y]
        else:
            agent.step_x = new_step_x
            agent.step_y = new_step_y
            
            agent_step(agent, x, y, grid, grid_size, garbage_bins, 
                      bin_rubbish_counts, litter_multiplier)
            
            new_x = x + new_step_x
            new_y = y + new_step_y
            x_positions[i].append(new_x)
            y_positions[i].append(new_y)


def distribute_bins(num_bins, grid_size):
    """Automatically distribute bins in a grid pattern"""
    bins_per_row = int(np.ceil(np.sqrt(num_bins)))
    spacing = grid_size // (bins_per_row + 1)
    
    bins = []
    for i in range(num_bins):
        row = i // bins_per_row
        col = i % bins_per_row
        x = spacing * (col + 1)
        y = spacing * (row + 1)
        bins.append((x, y))
    
    return bins


# Sidebar controls
with st.sidebar:
    st.header("⚙️ Simulation Parameters")
    
    st.markdown("### Environment Setup")
    grid_size = st.slider(
        "Grid Size", 
        min_value=21, 
        max_value=81, 
        value=61, 
        step=10,
        help="Size of the park grid (larger = more space)"
    )
    
    num_agents = st.slider(
        "Number of Agents", 
        min_value=50, 
        max_value=500, 
        value=200, 
        step=50,
        help="Number of people in the park"
    )
    
    num_bins = st.slider(
        "Number of Bins", 
        min_value=1, 
        max_value=16, 
        value=4,
        help="Number of garbage bins distributed in the park"
    )
    
    st.markdown("### Behavior Parameters")
    litter_multiplier = st.slider(
        "Litter Influence", 
        min_value=0.0, 
        max_value=4.0, 
        value=2.0, 
        step=0.5,
        help="How much existing litter influences littering behavior (0 = no influence)"
    )
    
    num_steps = st.slider(
        "Simulation Steps", 
        min_value=50, 
        max_value=500, 
        value=200, 
        step=50,
        help="How many time steps to simulate"
    )
    
    st.markdown("---")
    
    run_simulation = st.button("🚀 Run Simulation", type="primary", use_container_width=True)
    
    st.markdown("---")
    
    with st.expander("ℹ️ About This Model"):
        st.markdown("""
        **Key Assumptions:**
        - Agents move randomly through the park
        - Personal propensity to litter varies between individuals
        - Existing litter nearby agent increases likelihood of littering (social influence)
        - Agents dispose of litter when near bins
        - Agents exit and re-enter at boundaries
        
        **What This Shows:**
        This simulation demonstrates how individual behavior and social 
        norms combine to create emergent patterns of litter accumulation.
        """)

# Initialize session state for storing results
if 'simulation_run' not in st.session_state:
    st.session_state.simulation_run = False

# Run simulation
if run_simulation:
    st.session_state.simulation_run = True
    
    # Initialize simulation
    with st.spinner("🔄 Initializing simulation..."):
        agents = [Agent() for _ in range(num_agents)]
        x_positions = [[random.randint(0, grid_size - 1)] for _ in range(num_agents)]
        y_positions = [[random.randint(0, grid_size - 1)] for _ in range(num_agents)]
        grid = np.zeros((grid_size, grid_size), dtype=int)
        
        garbage_bins = distribute_bins(num_bins, grid_size)
        bin_rubbish_counts = {bin_loc: 0 for bin_loc in garbage_bins}
        
        # Track metrics over time
        ground_rubbish_accumulator = []
        bin_rubbish_accumulator = []
        clumped_rubbish_accumulator = []
        agent_rubbish_accumulator = []
    
    # Progress bar
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    # Run simulation steps
    for step in range(num_steps):
        status_text.text(f"Running simulation... Step {step + 1}/{num_steps}")
        progress_bar.progress((step + 1) / num_steps)
        
        execute_single_step(agents, x_positions, y_positions, grid_size, 
                          garbage_bins, bin_rubbish_counts, grid, litter_multiplier)
        
        # Track metrics
        ground_rubbish = np.sum(grid)
        bin_rubbish = sum(bin_rubbish_counts.values())
        clumped_ratio = calculate_clumped_rubbish(grid, grid_size)
        agent_rubbish = sum(agent.litter_count for agent in agents)
        
        ground_rubbish_accumulator.append(ground_rubbish)
        bin_rubbish_accumulator.append(bin_rubbish)
        clumped_rubbish_accumulator.append(clumped_ratio)
        agent_rubbish_accumulator.append(agent_rubbish)
    
    progress_bar.empty()
    status_text.empty()
    
    # Store results in session state
    st.session_state.grid = grid
    st.session_state.bin_rubbish_counts = bin_rubbish_counts
    st.session_state.garbage_bins = garbage_bins
    st.session_state.ground_rubbish_accumulator = ground_rubbish_accumulator
    st.session_state.bin_rubbish_accumulator = bin_rubbish_accumulator
    st.session_state.clumped_rubbish_accumulator = clumped_rubbish_accumulator
    st.session_state.agent_rubbish_accumulator = agent_rubbish_accumulator
    st.session_state.agents = agents
    st.session_state.x_positions = x_positions
    st.session_state.y_positions = y_positions

# Display results if simulation has been run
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
        st.metric(
            label="Litter on Ground",
            value=f"{int(total_ground):,}",
            delta=None
        )
    
    with col2:
        st.metric(
            label="Litter in Bins",
            value=f"{int(total_bins):,}",
            delta=None
        )
    
    with col3:
        st.metric(
            label="Total Litter Generated",
            value=f"{int(total_litter):,}",
            delta=None
        )
    
    with col4:
        st.metric(
            label="Clumping Ratio",
            value=f"{final_clumping:.1%}",
            delta=None,
            help="Percentage of litter items adjacent to other litter"
        )
    
    # Create tabs for different visualizations
    tab1, tab2, tab3, tab4 = st.tabs(["🗺️ Spatial Distribution", "📈 Trends Over Time", "🗑️ Bin Analysis", "📋 Data Export"])
    
    with tab1:
        st.markdown("### Litter Distribution Heatmap")
        st.markdown("*Darker colors indicate higher concentrations of litter*")
        
        # Create heatmap
        fig_heatmap = go.Figure(data=go.Heatmap(
            z=st.session_state.grid,
            colorscale='YlOrBr',
            colorbar=dict(title="Litter Items"),
            hoverongaps=False
        ))
        
        # Add bin locations as scatter points
        bin_x = [bin[0] for bin in st.session_state.garbage_bins]
        bin_y = [bin[1] for bin in st.session_state.garbage_bins]
        
        fig_heatmap.add_trace(go.Scatter(
            x=bin_x,
            y=bin_y,
            mode='markers',
            marker=dict(
                size=15,
                color='green',
                symbol='circle',
                line=dict(color='darkgreen', width=2)
            ),
            name='Garbage Bins',
            hovertemplate='Bin Location<br>X: %{x}<br>Y: %{y}<extra></extra>'
        ))
        
        fig_heatmap.update_layout(
            title="Final Litter Distribution in Park",
            xaxis_title="X Position",
            yaxis_title="Y Position",
            height=600,
            hovermode='closest'
        )
        
        st.plotly_chart(fig_heatmap, use_container_width=True)
        
        # Insights
        st.markdown("#### 🔍 Spatial Insights")
        col1, col2 = st.columns(2)
        
        with col1:
            max_litter_cell = np.max(st.session_state.grid)
            max_location = np.unravel_index(np.argmax(st.session_state.grid), st.session_state.grid.shape)
            st.info(f"**Hotspot:** The highest litter concentration is {max_litter_cell} items at location ({max_location[1]}, {max_location[0]})")
        
        with col2:
            cells_with_litter = np.sum(st.session_state.grid > 0)
            total_cells = grid_size * grid_size
            coverage = (cells_with_litter / total_cells) * 100
            st.info(f"**Coverage:** {coverage:.1f}% of the park has visible litter ({cells_with_litter:,} of {total_cells:,} cells)")
    
    with tab2:
        st.markdown("### Litter Accumulation Over Time")
        
        # Create time series plot
        steps = list(range(len(st.session_state.ground_rubbish_accumulator)))
        
        fig_time = make_subplots(
            rows=2, cols=1,
            subplot_titles=("Litter Distribution", "Clumping Behavior"),
            vertical_spacing=0.12,
            row_heights=[0.6, 0.4]
        )
        
        # Top plot - Litter distribution
        fig_time.add_trace(
            go.Scatter(
                x=steps, 
                y=st.session_state.ground_rubbish_accumulator,
                name="On Ground",
                line=dict(color='#8b4513', width=2),
                fill='tozeroy',
                fillcolor='rgba(139, 69, 19, 0.3)'
            ),
            row=1, col=1
        )
        
        fig_time.add_trace(
            go.Scatter(
                x=steps, 
                y=st.session_state.bin_rubbish_accumulator,
                name="In Bins",
                line=dict(color='#2d5016', width=2),
                fill='tozeroy',
                fillcolor='rgba(45, 80, 22, 0.3)'
            ),
            row=1, col=1
        )
        
        fig_time.add_trace(
            go.Scatter(
                x=steps, 
                y=st.session_state.agent_rubbish_accumulator,
                name="Held by Agents",
                line=dict(color='#ff6b6b', width=2, dash='dot')
            ),
            row=1, col=1
        )
        
        total_litter = [g + b for g, b in zip(st.session_state.ground_rubbish_accumulator, 
                                               st.session_state.bin_rubbish_accumulator)]
        fig_time.add_trace(
            go.Scatter(
                x=steps, 
                y=total_litter,
                name="Total Generated",
                line=dict(color='#3a4a2f', width=3)
            ),
            row=1, col=1
        )
        
        # Bottom plot - Clumping
        fig_time.add_trace(
            go.Scatter(
                x=steps, 
                y=st.session_state.clumped_rubbish_accumulator,
                name="Clumping Ratio",
                line=dict(color='#4a5f3d', width=2),
                fill='tozeroy',
                fillcolor='rgba(74, 95, 61, 0.3)'
            ),
            row=2, col=1
        )
        
        fig_time.update_xaxes(title_text="Time Steps", row=2, col=1)
        fig_time.update_yaxes(title_text="Litter Count", row=1, col=1)
        fig_time.update_yaxes(title_text="Clumping Ratio", range=[0, 1], row=2, col=1)
        
        fig_time.update_layout(
            height=700,
            hovermode='x unified',
            showlegend=True,
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.02,
                xanchor="right",
                x=1
            )
        )
        
        st.plotly_chart(fig_time, use_container_width=True)
        
        # Trend insights
        st.markdown("#### 📊 Trend Analysis")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            final_ground = st.session_state.ground_rubbish_accumulator[-1]
            final_bins = st.session_state.bin_rubbish_accumulator[-1]
            bin_percentage = (final_bins / (final_ground + final_bins)) * 100 if (final_ground + final_bins) > 0 else 0
            st.info(f"**Bin Usage:** {bin_percentage:.1f}% of all litter ended up in bins")
        
        with col2:
            initial_clumping = st.session_state.clumped_rubbish_accumulator[10] if len(st.session_state.clumped_rubbish_accumulator) > 10 else 0
            clumping_change = (final_clumping - initial_clumping) * 100
            st.info(f"**Clumping Trend:** {clumping_change:+.1f} percentage points from start to finish")
        
        with col3:
            avg_generation_rate = total_litter[-1] / len(steps) if steps else 0
            st.info(f"**Generation Rate:** {avg_generation_rate:.2f} items per time step on average")
    
    with tab3:
        st.markdown("### Garbage Bin Analysis")
        
        # Prepare bin data
        bin_data = []
        for (x, y), count in st.session_state.bin_rubbish_counts.items():
            bin_data.append({
                'Location': f'({x}, {y})',
                'X': x,
                'Y': y,
                'Litter Count': count
            })
        
        bin_df = pd.DataFrame(bin_data).sort_values('Litter Count', ascending=False)
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            # Bar chart of bin usage
            fig_bins = go.Figure(data=[
                go.Bar(
                    x=bin_df['Location'],
                    y=bin_df['Litter Count'],
                    marker_color='#2d5016',
                    text=bin_df['Litter Count'],
                    textposition='auto',
                )
            ])
            
            fig_bins.update_layout(
                title="Litter Count by Bin Location",
                xaxis_title="Bin Location",
                yaxis_title="Litter Count",
                height=400
            )
            
            st.plotly_chart(fig_bins, use_container_width=True)
        
        with col2:
            # Show bin statistics table
            st.markdown("#### Bin Statistics")
            st.dataframe(
                bin_df[['Location', 'Litter Count']].style.format({'Litter Count': '{:,.0f}'}),
                hide_index=True,
                use_container_width=True
            )
            
            # Summary stats
            st.markdown("---")
            avg_bin_usage = bin_df['Litter Count'].mean()
            max_bin_usage = bin_df['Litter Count'].max()
            min_bin_usage = bin_df['Litter Count'].min()
            
            st.markdown(f"""
            **Average per bin:** {avg_bin_usage:.0f} items  
            **Most used bin:** {max_bin_usage:.0f} items  
            **Least used bin:** {min_bin_usage:.0f} items
            """)
    
    with tab4:
        st.markdown("### Export Simulation Data")
        
        st.markdown("""
        Download the simulation results for further analysis in Python, R, or Excel.
        """)
        
        # Prepare time series data
        time_series_df = pd.DataFrame({
            'Step': range(len(st.session_state.ground_rubbish_accumulator)),
            'Ground_Litter': st.session_state.ground_rubbish_accumulator,
            'Bin_Litter': st.session_state.bin_rubbish_accumulator,
            'Agent_Litter': st.session_state.agent_rubbish_accumulator,
            'Clumping_Ratio': st.session_state.clumped_rubbish_accumulator
        })
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("#### Time Series Data")
            st.dataframe(time_series_df.head(10), use_container_width=True)
            
            csv_time = time_series_df.to_csv(index=False)
            st.download_button(
                label="📥 Download Time Series CSV",
                data=csv_time,
                file_name="litter_simulation_timeseries.csv",
                mime="text/csv",
                use_container_width=True
            )
        
        with col2:
            st.markdown("#### Spatial Grid Data")
            grid_df = pd.DataFrame(st.session_state.grid)
            st.dataframe(grid_df.head(10), use_container_width=True)
            
            csv_grid = grid_df.to_csv(index=False)
            st.download_button(
                label="📥 Download Spatial Grid CSV",
                data=csv_grid,
                file_name="litter_simulation_grid.csv",
                mime="text/csv",
                use_container_width=True
            )

else:
    # Show instructions if simulation hasn't been run yet
    st.info("👈 Adjust the simulation parameters in the sidebar and click **Run Simulation** to begin!")
    
    st.markdown("""
    ## How This Simulation Works
    
    This agent-based model simulates litter accumulation in a public park based on:
    
    **Individual Factors:**
    - Each agent (person) has a unique propensity to litter
    - Agents generate litter over time as they move through the park
    - Movement patterns include inertia (smooth, realistic paths)
    
    **Social Influence:**
    - The presence of existing litter increases the likelihood that agents will litter
    - This "broken windows" effect is controlled by the **Litter Influence** parameter
    - Higher values mean existing litter has a stronger effect on behavior
    
    **Environmental Factors:**
    - Garbage bins are distributed throughout the park
    - When agents come near a bin, they dispose of all their litter
    - The number and distribution of bins affects overall litter levels
    
    **Key Research Question:**
    *How do individual behavior and social norms interact to create patterns of litter accumulation?*
    
    ### Recommended Experiments
    
    Try these parameter combinations to explore different scenarios:
    
    1. **Baseline Scenario:** Default settings to see typical behavior
    2. **High Social Influence:** Set Litter Influence to 4.0 - observe clustering
    3. **No Social Influence:** Set Litter Influence to 0.0 - see random distribution
    4. **Bin Density Test:** Compare 2 bins vs 16 bins with same agent count
    5. **Crowding Effect:** Run with 500 agents vs 50 agents
    """)

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #5a6c4d; padding: 20px;'>
    <p><strong>Park Litter Simulation</strong> | Agent-Based Modeling for Environmental Behavior</p>
    <p style='font-size: 0.9em;'>Developed as part of Master of Data Science coursework</p>
</div>
""", unsafe_allow_html=True)
