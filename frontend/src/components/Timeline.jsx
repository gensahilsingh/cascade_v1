import React, { useState, useEffect } from 'react';
import { Play, Pause, FastForward, SkipBack } from 'lucide-react';

export default function Timeline({ currentDay, setCurrentDay, simulationData, setSimulationData }) {
    const [isPlaying, setIsPlaying] = useState(false);
    const [loading, setLoading] = useState(false);

    // Auto playback effect
    useEffect(() => {
        let interval;
        if (isPlaying && simulationData && currentDay < simulationData.timeline.length - 1) {
            interval = setInterval(() => {
                setCurrentDay(prev => prev + 1);
            }, 100); // 100ms per day
        } else if (currentDay >= (simulationData?.timeline.length || 0) - 1) {
            setIsPlaying(false);
        }
        return () => clearInterval(interval);
    }, [isPlaying, currentDay, simulationData, setCurrentDay]);

    const handleSimulate = async () => {
        setLoading(true);
        try {
            // Query LLM first for parameters
            const llmRes = await fetch("http://localhost:8000/api/infer_parameters", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ description: "Highly infectious airborne virus with 3-day incubation period, 10% severe cases requiring hospitalization." })
            });
            const { parameters } = await llmRes.json();

            // Feed into ODE/Spatial engine
            const simRes = await fetch("http://localhost:8000/api/simulate", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ parameters, days: 150, num_nodes: 5000 })
            });

            const data = await simRes.json();
            setSimulationData(data);
            setCurrentDay(0);
            setIsPlaying(true);
        } catch (e) {
            console.error("Simulation failed. Ensure backend is running.", e);
            // Fallback mock data generation for UI demonstration purposes if backend is down
            generateMockData();
        }
        setLoading(false);
    };

    const generateMockData = () => {
        // Generate 5000 random nodes
        const nodes = Array.from({ length: 5000 }, () => [Math.random(), Math.random()]);
        // Generate 150 days of timeline
        const timeline = [];
        for (let d = 0; d < 150; d++) {
            const peak = 50;
            const width = 20;
            const globalProgress = Math.exp(-0.5 * Math.pow((d - peak) / width, 2));

            const node_inf = nodes.map(() => {
                const r = Math.random();
                return r < globalProgress ? Math.random() * 5000 * globalProgress : 0;
            });

            timeline.push({
                day: d,
                node_infections: node_inf,
                global_stats: {
                    S: 7e9 - globalProgress * 1e8, E: globalProgress * 2e7,
                    I: globalProgress * 1e8, R: d > 50 ? (d - 50) * 1e7 : 0, D: d > 60 ? (d - 60) * 1e6 : 0
                }
            });
        }
        setSimulationData({ nodes, populations: nodes.map(() => 100000), timeline });
        setCurrentDay(0);
        setIsPlaying(true);
    };

    const totalDays = simulationData?.timeline.length || 0;
    const currentStats = simulationData?.timeline[currentDay]?.global_stats;

    return (
        <div style={{
            position: 'absolute', bottom: '40px', left: '50%', transform: 'translateX(-50%)',
            width: '80%', maxWidth: '800px',
            background: 'rgba(10, 10, 15, 0.85)',
            backdropFilter: 'blur(12px)',
            border: '1px solid rgba(255,255,255,0.08)',
            borderRadius: '16px',
            padding: '24px',
            boxShadow: '0 20px 40px rgba(0,0,0,0.5)',
            color: 'white'
        }}>

            {/* Metrics Row */}
            <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '20px', fontSize: '14px' }}>
                <div>
                    <div style={{ color: '#888' }}>Day</div>
                    <div style={{ fontSize: '24px', fontWeight: 'bold' }}>{currentDay}</div>
                </div>
                <div>
                    <div style={{ color: '#888' }}>Global Active I</div>
                    <div style={{ fontSize: '24px', fontWeight: 'bold', color: '#ff0844' }}>
                        {currentStats ? new Intl.NumberFormat('en-US').format(Math.round(currentStats.I)) : '--'}
                    </div>
                </div>
                <div>
                    <div style={{ color: '#888' }}>Recovered</div>
                    <div style={{ fontSize: '24px', fontWeight: 'bold', color: '#00f2fe' }}>
                        {currentStats ? new Intl.NumberFormat('en-US').format(Math.round(currentStats.R)) : '--'}
                    </div>
                </div>
                <div>
                    <div style={{ color: '#888' }}>Deceased</div>
                    <div style={{ fontSize: '24px', fontWeight: 'bold', color: '#888' }}>
                        {currentStats ? new Intl.NumberFormat('en-US').format(Math.round(currentStats.D)) : '--'}
                    </div>
                </div>
            </div>

            {/* Timeline Controls Row */}
            <div style={{ display: 'flex', alignItems: 'center', gap: '20px' }}>
                <button
                    onClick={handleSimulate}
                    disabled={loading}
                    style={{
                        padding: '10px 20px',
                        background: 'linear-gradient(45deg, #ff0844, #ffb199)',
                        border: 'none', borderRadius: '8px',
                        color: 'white', fontWeight: 'bold',
                        cursor: loading ? 'wait' : 'pointer'
                    }}>
                    {loading ? 'Initializing LLM & Engine...' : 'Run Simulation'}
                </button>

                <div style={{ display: 'flex', gap: '8px' }}>
                    <button
                        onClick={() => setCurrentDay(0)}
                        style={{ background: 'transparent', border: 'none', color: 'white', cursor: 'pointer' }}>
                        <SkipBack size={20} />
                    </button>
                    <button
                        onClick={() => setIsPlaying(!isPlaying)}
                        style={{ background: 'transparent', border: 'none', color: 'white', cursor: 'pointer' }}>
                        {isPlaying ? <Pause size={24} fill="currentColor" /> : <Play size={24} fill="currentColor" />}
                    </button>
                </div>

                <input
                    type="range"
                    min={0}
                    max={totalDays > 0 ? totalDays - 1 : 100}
                    value={currentDay}
                    onChange={(e) => {
                        setCurrentDay(parseInt(e.target.value));
                        setIsPlaying(false);
                    }}
                    disabled={!simulationData}
                    style={{
                        flex: 1,
                        accentColor: '#4facfe',
                        cursor: 'pointer'
                    }}
                />
            </div>

        </div>
    );
}
