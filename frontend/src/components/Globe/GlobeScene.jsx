import React, { useRef, useMemo, useEffect } from 'react';
import { Canvas, useFrame, extend } from '@react-three/fiber';
import { OrbitControls, Stars } from '@react-three/drei';
import * as THREE from 'three';

// Convert [0..1, 0..1] to point on a sphere of radius R
const MathUtils = {
    polarToCartesian: (latNorm, lonNorm, radius) => {
        const lat = (latNorm - 0.5) * Math.PI;
        const lon = (lonNorm - 0.5) * 2 * Math.PI;
        const x = radius * Math.cos(lat) * Math.cos(lon);
        const y = radius * Math.sin(lat);
        const z = radius * Math.cos(lat) * Math.sin(lon);
        return new THREE.Vector3(x, y, z);
    }
};

const NodesInstanced = ({ positions, currentDayData }) => {
    const meshRef = useRef();
    const dummy = useMemo(() => new THREE.Object3D(), []);

    // Calculate spatial coordinates once
    const spatialPoints = useMemo(() => {
        if (!positions) return [];
        return positions.map(pos => MathUtils.polarToCartesian(pos[0], pos[1], 10.05));
    }, [positions]);

    useEffect(() => {
        if (!meshRef.current || !spatialPoints.length) return;

        // Position instanced meshes
        spatialPoints.forEach((pos, i) => {
            dummy.position.copy(pos);
            dummy.scale.set(1, 1, 1);
            // Small random rotation for variety
            dummy.lookAt(new THREE.Vector3(0, 0, 0));
            dummy.updateMatrix();
            meshRef.current.setMatrixAt(i, dummy.matrix);
        });
        meshRef.current.instanceMatrix.needsUpdate = true;
    }, [spatialPoints, dummy]);

    // Update colors based on infection count
    useEffect(() => {
        if (!meshRef.current || !currentDayData || !positions) return;

        const infections = currentDayData.node_infections;
        const color = new THREE.Color();

        for (let i = 0; i < positions.length; i++) {
            const inf = infections[i];
            // Blueish for zero infection, intense red for high infection
            if (inf < 1) {
                color.setHSL(0.6, 0.8, 0.2); // Dark blue / susceptible
            } else {
                // Cap at some arbitrary max for visual scale, e.g. 10k highly infected
                const intensity = Math.min(inf / 5000, 1.0);
                color.setHSL(0.0, 1.0, 0.3 + (intensity * 0.5)); // Glow red
            }
            meshRef.current.setColorAt(i, color);
        }
        meshRef.current.instanceColor.needsUpdate = true;
    }, [currentDayData, positions]);

    if (!positions || positions.length === 0) return null;

    return (
        <instancedMesh ref={meshRef} args={[null, null, positions.length]}>
            {/* Hexagon or small low-poly cylinder for nodes */}
            <cylinderGeometry args={[0.03, 0.03, 0.1, 6]} />
            <meshBasicMaterial toneMapped={false} />
        </instancedMesh>
    );
};

const EarthCore = () => (
    <mesh>
        <sphereGeometry args={[10, 64, 64]} />
        <meshStandardMaterial
            color="#0a0a0a"
            roughness={0.8}
            metalness={0.2}
            wireframe={true}
            transparent
            opacity={0.15}
        />
    </mesh>
);

const TransmissionLines = ({ positions, currentDayData }) => {
    // A visual representation of transmission using bezier curves.
    // In a full WebGL implementation, we would use instanced lines or TubeGeometry.
    // For performance and brevity in React without raw shaders:
    // We render a few curved lines representing major active transmission corridors.
    const curves = useMemo(() => {
        if (!positions || !currentDayData) return [];
        // Extract top active nodes to draw curves between them
        const active = [];
        currentDayData.node_infections.forEach((inf, i) => {
            if (inf > 100) active.push(i);
        });

        // Randomly connect some highly active nodes
        const lines = [];
        const limit = Math.min(active.length, 50); // Cap lines for performance
        for (let j = 0; j < limit - 1; j++) {
            const idx1 = active[j];
            const idx2 = active[j + 1];

            const p1 = MathUtils.polarToCartesian(positions[idx1][0], positions[idx1][1], 10.05);
            const p2 = MathUtils.polarToCartesian(positions[idx2][0], positions[idx2][1], 10.05);

            // Peak height based on distance
            const dist = p1.distanceTo(p2);
            const mid = p1.clone().lerp(p2, 0.5).normalize().multiplyScalar(10.05 + dist * 0.3);

            const curve = new THREE.QuadraticBezierCurve3(p1, mid, p2);
            lines.push(curve.getPoints(20));
        }
        return lines;
    }, [positions, currentDayData]);

    return (
        <group>
            {curves.map((points, idx) => (
                <line key={idx}>
                    <bufferGeometry>
                        <float32BufferAttribute attach="attributes-position" count={points.length} array={new Float32Array(points.flatMap(p => [p.x, p.y, p.z]))} itemSize={3} />
                    </bufferGeometry>
                    <lineBasicMaterial color="#ff0844" transparent opacity={0.6} blending={THREE.AdditiveBlending} />
                </line>
            ))}
        </group>
    );
}

export default function GlobeScene({ currentDay, simulationData }) {
    // If data is unavailable, we show empty earth
    const positions = simulationData?.nodes;
    const currentDayData = simulationData?.timeline?.[currentDay];

    return (
        <div style={{ width: '100%', height: '100%', background: '#000' }}>
            <Canvas camera={{ position: [0, 0, 25], fov: 45 }} gl={{ antialias: true, alpha: false }}>
                <color attach="background" args={['#020205']} />

                <ambientLight intensity={0.5} />
                <directionalLight position={[10, 10, 5]} intensity={1.5} color="#ffffff" />
                <directionalLight position={[-10, -10, -5]} intensity={0.5} color="#4facfe" />

                <Stars radius={100} depth={50} count={5000} factor={4} saturation={0} fade speed={1} />

                <group rotation={[0.2, 0, 0]}>
                    <EarthCore />
                    {positions && currentDayData && (
                        <>
                            <NodesInstanced positions={positions} currentDayData={currentDayData} />
                            <TransmissionLines positions={positions} currentDayData={currentDayData} />
                        </>
                    )}
                </group>

                <OrbitControls
                    enablePan={false}
                    minDistance={12}
                    maxDistance={40}
                    autoRotate={!simulationData}
                    autoRotateSpeed={0.5}
                />
            </Canvas>
        </div>
    );
}
