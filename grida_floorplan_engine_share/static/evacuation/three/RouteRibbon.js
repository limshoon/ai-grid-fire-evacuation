import * as THREE from "three";

const VERTEX_SHADER = `
  attribute float routeProgress;
  attribute float routeSide;
  varying float vProgress;
  varying float vSide;
  void main() {
    vProgress = routeProgress;
    vSide = routeSide;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  }
`;

const FRAGMENT_SHADER = `
  uniform vec3 routeColor;
  uniform float revealProgress;
  uniform float pulsePosition;
  uniform float pulseWidth;
  uniform float opacity;
  varying float vProgress;
  varying float vSide;
  void main() {
    float revealed = 1.0 - smoothstep(revealProgress, revealProgress + 0.025, vProgress);
    float edgeFade = 1.0 - 0.72 * smoothstep(0.58, 1.0, abs(vSide));
    float delta = abs(vProgress - pulsePosition);
    delta = min(delta, 1.0 - delta);
    float pulse = exp(-pow(delta / pulseWidth, 2.0));
    float alpha = revealed * edgeFade * opacity * (0.48 + pulse * 0.52);
    if (alpha < 0.015) discard;
    vec3 emission = routeColor * (0.82 + pulse * 1.75);
    gl_FragColor = vec4(emission, alpha);
  }
`;

function disposeObject(object) {
  object.traverse((child) => {
    child.geometry?.dispose?.();
    if (Array.isArray(child.material)) {
      child.material.forEach((material) => material.dispose());
    } else {
      child.material?.dispose?.();
    }
  });
}

function triangleGeometry(size = 0.42) {
  const shape = new THREE.Shape();
  shape.moveTo(size, 0);
  shape.lineTo(-size * 0.7, size * 0.58);
  shape.lineTo(-size * 0.7, -size * 0.58);
  shape.closePath();
  return new THREE.ShapeGeometry(shape);
}

export class RouteRibbon {
  constructor(scene, toWorld) {
    this.scene = scene;
    this.toWorld = toWorld;
    this.group = new THREE.Group();
    this.group.name = "EvacuationRouteRibbon";
    this.scene.add(this.group);
    this.progress = 0;
    this.time = 0;
    this.duration = 8;
    this.playing = true;
    this.speed = 1;
    this.arrowMeshes = [];
    this.routeLengthM = 0;
    this.path = [];
    this.material = null;
  }

  clear() {
    disposeObject(this.group);
    this.scene.remove(this.group);
    this.group = new THREE.Group();
    this.group.name = "EvacuationRouteRibbon";
    this.scene.add(this.group);
    this.arrowMeshes = [];
    this.material = null;
    this.path = [];
    this.routeLengthM = 0;
  }

  setRoute(pathModelMm, options = {}) {
    this.clear();
    if (!Array.isArray(pathModelMm) || pathModelMm.length < 2) {
      return;
    }

    const elevationM = Number(options.elevationM ?? 0.22);
    const rawPoints = pathModelMm.map((point) =>
      this.toWorld(point, elevationM),
    );
    const curve = new THREE.CatmullRomCurve3(rawPoints, false, "centripetal", 0.2);
    const divisions = Math.min(520, Math.max(80, rawPoints.length * 2));
    this.path = curve.getPoints(divisions);
    this.routeLengthM = curve.getLength();
    this.duration = Math.min(15, Math.max(4, this.routeLengthM / 1.2));

    const width = Math.min(1.2, Math.max(0.7, Number(options.widthM || 0.86)));
    const positions = [];
    const indices = [];
    const progress = [];
    const sides = [];
    for (let index = 0; index < this.path.length; index += 1) {
      const point = this.path[index];
      const previous = this.path[Math.max(0, index - 1)];
      const next = this.path[Math.min(this.path.length - 1, index + 1)];
      const tangent = next.clone().sub(previous).setY(0).normalize();
      const normal = new THREE.Vector3(-tangent.z, 0, tangent.x);
      const p = index / (this.path.length - 1);
      [-1, 1].forEach((side) => {
        const vertex = point.clone().addScaledVector(normal, side * width * 0.5);
        positions.push(vertex.x, vertex.y, vertex.z);
        progress.push(p);
        sides.push(side);
      });
      if (index < this.path.length - 1) {
        const offset = index * 2;
        indices.push(offset, offset + 1, offset + 2);
        indices.push(offset + 1, offset + 3, offset + 2);
      }
    }

    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
    geometry.setAttribute(
      "routeProgress",
      new THREE.Float32BufferAttribute(progress, 1),
    );
    geometry.setAttribute("routeSide", new THREE.Float32BufferAttribute(sides, 1));
    geometry.setIndex(indices);
    geometry.computeVertexNormals();

    this.material = new THREE.ShaderMaterial({
      vertexShader: VERTEX_SHADER,
      fragmentShader: FRAGMENT_SHADER,
      transparent: true,
      depthWrite: false,
      depthTest: false,
      side: THREE.DoubleSide,
      blending: THREE.NormalBlending,
      uniforms: {
        routeColor: { value: new THREE.Color(options.color || "#19e56f") },
        revealProgress: { value: 0 },
        pulsePosition: { value: 0 },
        pulseWidth: { value: 0.065 },
        opacity: { value: Number(options.opacity || 0.92) },
      },
    });
    const mesh = new THREE.Mesh(geometry, this.material);
    mesh.renderOrder = 15;
    this.group.add(mesh);

    const arrowGeometry = triangleGeometry(Math.min(0.44, width * 0.42));
    const arrowMaterial = new THREE.MeshBasicMaterial({
      color: options.arrowColor || "#e9fff2",
      transparent: true,
      opacity: 0.92,
      side: THREE.DoubleSide,
      depthWrite: false,
      depthTest: false,
    });
    const spacingM = Math.max(1.6, Math.min(2.6, this.routeLengthM / 12));
    const count = Math.max(1, Math.floor(this.routeLengthM / spacingM));
    for (let index = 1; index <= count; index += 1) {
      const p = index / (count + 1);
      const point = curve.getPointAt(p);
      const tangent = curve.getTangentAt(p).setY(0).normalize();
      const arrow = new THREE.Mesh(arrowGeometry.clone(), arrowMaterial.clone());
      arrow.rotation.x = -Math.PI / 2;
      arrow.rotation.z = -Math.atan2(tangent.z, tangent.x);
      arrow.position.copy(point);
      arrow.position.y += 0.018;
      arrow.userData.routeProgress = p;
      arrow.renderOrder = 16;
      this.arrowMeshes.push(arrow);
      this.group.add(arrow);
    }

    this.addMarker(this.path[0], "#2a66ff", 0.24, "START");
    this.addMarker(this.path[this.path.length - 1], "#20c866", 0.3, "EXIT");
    this.replay();
  }

  addMarker(point, color, radius, name) {
    const geometry = new THREE.CylinderGeometry(radius, radius, 0.05, 32);
    const material = new THREE.MeshStandardMaterial({
      color,
      emissive: color,
      emissiveIntensity: 1.2,
      roughness: 0.4,
      depthTest: false,
    });
    const marker = new THREE.Mesh(geometry, material);
    marker.position.copy(point);
    marker.position.y += 0.03;
    marker.name = name;
    marker.renderOrder = 18;
    this.group.add(marker);
  }

  update(deltaSeconds) {
    if (this.playing && this.path.length > 1) {
      this.time += deltaSeconds * this.speed;
      this.progress = Math.min(1, this.time / this.duration);
    }
    if (!this.material) {
      return;
    }
    const pulse = (this.time / Math.max(1.8, this.duration * 0.35)) % 1;
    this.material.uniforms.revealProgress.value = this.progress;
    this.material.uniforms.pulsePosition.value = pulse;
    this.arrowMeshes.forEach((arrow) => {
      const visible = arrow.userData.routeProgress <= this.progress + 0.015;
      arrow.visible = visible;
      if (visible) {
        const distance = Math.abs(arrow.userData.routeProgress - pulse);
        arrow.material.opacity = distance < 0.12 ? 1 : 0.72;
      }
    });
  }

  getLeadPoint() {
    if (!this.path.length) {
      return null;
    }
    const index = Math.min(
      this.path.length - 1,
      Math.floor(this.progress * (this.path.length - 1)),
    );
    return this.path[index].clone();
  }

  setPlaying(playing) {
    this.playing = Boolean(playing);
  }

  setSpeed(speed) {
    this.speed = Number(speed) || 1;
  }

  replay() {
    this.progress = 0;
    this.time = 0;
    this.playing = true;
  }

  seek(progress) {
    this.progress = Math.min(1, Math.max(0, Number(progress) || 0));
    this.time = this.progress * this.duration;
    this.playing = false;
    this.update(0);
  }

  setVisible(visible) {
    this.group.visible = Boolean(visible);
  }

  dispose() {
    disposeObject(this.group);
    this.scene.remove(this.group);
  }
}
