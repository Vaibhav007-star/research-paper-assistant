import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

const TERM_COLORS = {
  'cs.CV': 0x22d3ee,
  'cs.LG': 0x8b5cf6,
  'cs.CL': 0x34d399,
  'cs.AI': 0xf59e0b,
  'stat.ML': 0xf472b6,
  'cs.NE': 0x60a5fa,
};

export class PaperManifold3D {
  constructor(container, onSelectPaper, onHover) {
    this.container = container;
    this.onSelectPaper = onSelectPaper;
    this.onHover = onHover;
    this.pickables = [];
    this.raycaster = new THREE.Raycaster();
    this.pointer = new THREE.Vector2();

    try {
      this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    } catch (e) {
      container.innerHTML = '<div style="display:grid;place-items:center;height:100%;color:var(--text-muted)">WebGL unavailable — see citation cards on the left.</div>';
      return;
    }

    const w = container.clientWidth || 640;
    const h = container.clientHeight || 520;
    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(45, w / h, 0.1, 200);
    this.camera.position.set(4.5, 3.6, 5.2);

    this.renderer.setSize(w, h);
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    container.prepend(this.renderer.domElement);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.06;

    const amb = new THREE.AmbientLight(0xffffff, 0.8);
    const pt = new THREE.PointLight(0x8b5cf6, 1.5, 30);
    pt.position.set(4, 6, 5);
    this.scene.add(amb, pt);

    this.baseGroup = new THREE.Group();
    this.queryGroup = new THREE.Group();
    this.scene.add(this.baseGroup, this.queryGroup);

    const grid = new THREE.GridHelper(6.5, 14, 0x334155, 0x1e293b);
    grid.position.y = -2.4;
    this.scene.add(grid);

    this.bindEvents();
    this.animate();
  }

  bindEvents() {
    window.addEventListener('resize', () => {
      if (!this.renderer) return;
      const w = this.container.clientWidth || 640;
      const h = this.container.clientHeight || 520;
      this.camera.aspect = w / h;
      this.camera.updateProjectionMatrix();
      this.renderer.setSize(w, h);
    });

    this.renderer.domElement.addEventListener('pointermove', (e) => {
      const rect = this.renderer.domElement.getBoundingClientRect();
      this.pointer.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
      this.pointer.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
      this.raycaster.setFromCamera(this.pointer, this.camera);
      const hits = this.raycaster.intersectObjects(this.pickables, false);
      if (hits.length > 0 && hits[0].object.userData?.label) {
        this.onHover(hits[0].object.userData.label);
        this.renderer.domElement.style.cursor = 'pointer';
      } else {
        this.renderer.domElement.style.cursor = 'grab';
      }
    });

    this.renderer.domElement.addEventListener('click', () => {
      this.raycaster.setFromCamera(this.pointer, this.camera);
      const hits = this.raycaster.intersectObjects(this.pickables, false);
      if (hits.length > 0 && hits[0].object.userData?.paperId !== undefined) {
        this.onSelectPaper(hits[0].object.userData.paperId);
      }
    });
  }

  setBackgroundPoints(sample) {
    if (!this.renderer) return;
    while (this.baseGroup.children.length > 0) {
      const obj = this.baseGroup.children.pop();
      obj.geometry?.dispose();
      obj.material?.dispose();
    }
    this.pickables = [];

    const positions = [];
    const colors = [];
    const c = new THREE.Color();

    (sample || []).forEach((p) => {
      positions.push(p.xyz[0], p.xyz[1], p.xyz[2]);
      c.setHex(TERM_COLORS[p.primary_term] || 0x64748b);
      colors.push(c.r, c.g, c.b);
    });

    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
    geo.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3));
    const mat = new THREE.PointsMaterial({
      size: 0.055,
      vertexColors: true,
      transparent: true,
      opacity: 0.55,
    });
    this.baseGroup.add(new THREE.Points(geo, mat));
  }

  highlightQuery(queryXyz, citations) {
    if (!this.renderer) return;
    while (this.queryGroup.children.length > 0) {
      const obj = this.queryGroup.children.pop();
      obj.geometry?.dispose();
      obj.material?.dispose();
    }
    this.pickables = [];

    if (!queryXyz) return;
    const qVec = new THREE.Vector3(queryXyz[0], queryXyz[1], queryXyz[2]);

    // Glowing Query Beacon
    const qGeo = new THREE.OctahedronGeometry(0.16, 1);
    const qMat = new THREE.MeshStandardMaterial({
      color: 0x22d3ee,
      emissive: 0x22d3ee,
      emissiveIntensity: 0.7,
    });
    const qMesh = new THREE.Mesh(qGeo, qMat);
    qMesh.position.copy(qVec);
    qMesh.userData = { label: 'Query Embedding Vector (SVD 1-3)' };
    this.queryGroup.add(qMesh);

    // Cited Paper Spheres + Citation Beams
    (citations || []).forEach((cit) => {
      const pVec = new THREE.Vector3(cit.xyz[0], cit.xyz[1], cit.xyz[2]);
      const sGeo = new THREE.SphereGeometry(0.11, 16, 16);
      const sMat = new THREE.MeshStandardMaterial({
        color: 0xf59e0b,
        emissive: 0xf59e0b,
        emissiveIntensity: 0.45,
      });
      const sphere = new THREE.Mesh(sGeo, sMat);
      sphere.position.copy(pVec);
      sphere.userData = {
        paperId: cit.id,
        label: `[#${cit.rank}] ${cit.title} (${cit.primary_term}, score ${cit.hybrid_score})`,
      };
      this.queryGroup.add(sphere);
      this.pickables.push(sphere);

      const lineGeo = new THREE.BufferGeometry().setFromPoints([qVec, pVec]);
      const lineMat = new THREE.LineBasicMaterial({
        color: 0x22d3ee,
        transparent: true,
        opacity: 0.75,
      });
      this.queryGroup.add(new THREE.Line(lineGeo, lineMat));
    });
  }

  animate() {
    if (!this.renderer) return;
    requestAnimationFrame(() => this.animate());
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  }
}
