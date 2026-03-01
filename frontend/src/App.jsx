import React, { useState } from 'react';
import GlobeScene from './components/Globe/GlobeScene';
import Timeline from './components/Timeline';
import Dashboard from './components/Dashboard';

export default function App() {
    const [view, setView] = useState('globe');

    // Shared state connecting the Timeline controls to the Globe
    const [currentDay, setCurrentDay] = useState(0);
    const [simulationData, setSimulationData] = useState(null);

    // In a real app we'd fetch this from the FastAPI backend.
    // For safety and instant runtime feedback in code generation, 
    // we mock the fetch or assume it's passed down.

    return (
        <div style={{ width: '100vw', height: '100vh', position: 'relative' }}>
            <div style={{
                position: 'absolute',
                top: 0, left: 0,
                padding: '24px',
                zIndex: 10,
                display: 'flex',
                gap: '20px',
                alignItems: 'center',
                background: 'linear-gradient(to bottom, rgba(0,0,0,0.8), transparent)',
                width: '100%'
            }}>
                <h1 style={{
                    margin: 0, fontSize: '24px', fontWeight: '800',
                    background: '-webkit-linear-gradient(#ff0844, #ffb199)',
                    WebkitBackgroundClip: 'text',
                    WebkitTextFillColor: 'transparent',
                    letterSpacing: '-0.5px'
                }}>
                    PANDEMIC_SIM
                </h1>

                <div style={{ display: 'flex', gap: '8px', marginLeft: '20px' }}>
                    <button
                        onClick={() => setView('globe')}
                        style={{
                            padding: '8px 16px',
                            background: view === 'globe' ? 'rgba(255,255,255,0.15)' : 'rgba(255,255,255,0.05)',
                            border: '1px solid rgba(255,255,255,0.1)',
                            color: 'white',
                            borderRadius: '6px',
                            cursor: 'pointer',
                            backdropFilter: 'blur(10px)',
                            transition: 'all 0.2s'
                        }}>
                        Global View
                    </button>
                    <button
                        onClick={() => setView('dashboard')}
                        style={{
                            padding: '8px 16px',
                            background: view === 'dashboard' ? 'rgba(255,255,255,0.15)' : 'rgba(255,255,255,0.05)',
                            border: '1px solid rgba(255,255,255,0.1)',
                            color: 'white',
                            borderRadius: '6px',
                            cursor: 'pointer',
                            backdropFilter: 'blur(10px)',
                            transition: 'all 0.2s'
                        }}>
                        Q1 Metrics
                    </button>
                </div>
            </div>

            {view === 'globe' ? (
                <>
                    <GlobeScene currentDay={currentDay} simulationData={simulationData} />
                    <Timeline currentDay={currentDay} setCurrentDay={setCurrentDay} simulationData={simulationData} setSimulationData={setSimulationData} />
                </>
            ) : (
                <Dashboard />
            )}
        </div>
    );
}
