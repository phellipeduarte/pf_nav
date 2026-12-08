# Roteiro — Go-to-point com Filtro de Partículas (ROS Noetic + Gazebo)

Dec 5, 2026 · @Phellipe

## Visão geral

O robô P3DX vai sozinho até um ponto usando a pose estimada por um filtro de partículas escrito por você, sobre um mapa conhecido. Tudo é feito do zero em ROS 1 Noetic + Gazebo Classic (Ubuntu 20.04), em Python: o filtro, o controlador go-to-point e o avaliador. O AMCL pronto do ROS entra só como referência de comparação, e a pose real do Gazebo só como gabarito, nunca como entrada do controlador.

&#91;embedded content: ciclo de navegação · 5 nós\]

O ciclo fecha pelo `/cmd_vel`: o robô anda, os sensores mudam, o filtro corrige a pose e o controlador recalcula o comando.

| Tópico | Tipo | Quem publica → quem usa |
| --- | --- | --- |
| `/odom` | nav\_msgs/Odometry | Gazebo → filtro (predição) |
| `/scan` | sensor\_msgs/LaserScan | Gazebo → filtro (correção) |
| `/map` | nav\_msgs/OccupancyGrid | map\_server → filtro |
| `/pf/pose` | geometry\_msgs/PoseStamped | filtro → controlador, avaliador |
| `/pf/particles` | geometry\_msgs/PoseArray | filtro → RViz |
| `/pf/spread` | geometry\_msgs/Vector3 | filtro → controlador |
| `/goal` | geometry\_msgs/PoseStamped | você (RViz ou rostopic pub) → controlador |
| `/cmd_vel` | geometry\_msgs/Twist | controlador → Gazebo |
| `/gazebo/model_states` | gazebo\_msgs/ModelStates | Gazebo → avaliador |
| `/ground_truth/pose` | geometry\_msgs/PoseStamped | avaliador → controlador, só para ajuste e linha de base |

Os nomes exatos dependem do modelo do P3DX que você usa (alguns publicam `/p3dx/odom`, `/p3dx/laser/scan`). Confirme com `rostopic list` e ajuste via `remap` no launch.

## Organização do código

Regra principal: a matemática fica num pacote Python puro (numpy, sem `rospy`) e os nós ROS só fazem entrada e saída. Assim você testa o filtro e o controlador com `pytest`, sem abrir o Gazebo, e cada nó fica com poucas dezenas de linhas.

```text
catkin_ws/src/pf_nav/
├── CMakeLists.txt            # catkin_python_setup() + catkin_install_python()
├── package.xml
├── setup.py                  # expõe src/pf_nav como pacote Python
├── config/
│   ├── pf.yaml               # N, alfas, sigma, limiares do filtro
│   └── controller.yaml       # ganhos, saturações, tolerância
├── launch/
│   ├── sim.launch            # Gazebo + mundo + P3DX
│   ├── mapping.launch        # sim + gmapping (gerar o mapa)
│   ├── localization.launch   # sim + map_server + filtro + RViz
│   ├── amcl.launch           # mesmo cenário com AMCL (comparação)
│   └── full.launch           # localization + controlador + avaliador
├── maps/                     # mundo.pgm, mundo.yaml
├── worlds/                   # mundo.world
├── rviz/                     # pf.rviz
├── src/pf_nav/               # LÓGICA PURA: numpy, sem rospy
│   ├── __init__.py
│   ├── geometry.py
│   ├── map_utils.py
│   ├── motion_model.py
│   ├── sensor_model.py
│   ├── resampling.py
│   ├── particle_filter.py
│   └── controller.py
├── scripts/                  # NÓS ROS: só I/O
│   ├── particle_filter_node.py
│   ├── go_to_point_node.py
│   ├── evaluator_node.py
│   └── analyze_results.py    # offline: CSV → gráficos
├── test/
│   ├── test_geometry.py
│   ├── test_motion_model.py
│   ├── test_sensor_model.py
│   ├── test_resampling.py
│   └── test_controller.py
└── results/                  # CSVs e figuras
```

### O que cada módulo expõe

| Arquivo | Classe / função | Entrada → saída |
| --- | --- | --- |
| `geometry.py` | `wrap_angle(a)` | ângulo(s) → mesmo(s) em \[−π, π\] |
| `geometry.py` | `yaw_from_quat(q)`, `quat_from_yaw(th)` | conversões para as mensagens ROS |
| `map_utils.py` | `OccupancyMap(info, data)` | metadados + grade do `/map` → objeto do mapa |
| `map_utils.py` | `.world_to_grid(x, y)` | metros → índices (i, j) + máscara de válidos |
| `map_utils.py` | `.distance_at(x, y)` | metros → distância à parede mais próxima (campo pré-calculado) |
| `map_utils.py` | `.sample_free(n, rng)` | n poses aleatórias em células livres |
| `motion_model.py` | `odometry_delta(prev, curr)` | duas poses (x, y, θ) → (δrot1, δtrans, δrot2) |
| `motion_model.py` | `sample_motion_odometry(P, delta, alphas, rng)` | partículas (N, 3) → partículas movidas com ruído |
| `sensor_model.py` | `LikelihoodFieldModel(omap, sigma, z_hit, z_rand, max_range)` | configura o modelo |
| `sensor_model.py` | `.log_likelihood(P, ranges, angles, laser_offset)` | partículas + feixes → log-peso (N,) |
| `resampling.py` | `effective_sample_size(w)` | pesos → N\_eff |
| `resampling.py` | `systematic_resample(w, rng)` | pesos → índices escolhidos (N,) |
| `particle_filter.py` | `ParticleFilter(n, alphas, sensor, rng)` | junta tudo; guarda `P` e `w` |
| `particle_filter.py` | `.init_gaussian(pose, std)`, `.init_uniform(omap)` | inicializa |
| `particle_filter.py` | `.predict(delta)`, `.update(ranges, angles)`, `.resample_if_needed()` | um ciclo do filtro |
| `particle_filter.py` | `.estimate()`, `.spread()` | (x̂, ŷ, θ̂) e (σx, σy) |
| `controller.py` | `GoToPointController(k_rho, k_alpha, v_max, w_max, tol)` | configura o controlador de goal |
| `controller.py` | `PathFollowingController(v, w_max, lookahead, tol)` | configura Pure Pursuit para uma rota |
| `controller.py` | `GoToPointController.compute(pose, goal)` | pose + goal → (v, ω, chegou) |
| `controller.py` | `PathFollowingController.compute(pose, path)` | pose + rota → (v, ω, chegou) |

### Esqueleto de um nó (mesmo padrão nos três)

1. `#!/usr/bin/env python3` na primeira linha e `chmod +x` no arquivo.
2. Uma classe, por exemplo `ParticleFilterNode`. No `__init__`, nesta ordem: ler parâmetros com `rospy.get_param('~nome')`, esperar dados fixos (`rospy.wait_for_message('/map', OccupancyGrid)`, TF do laser), construir os objetos do `src/pf_nav`, criar publishers e por último os subscribers.
3. Um método por callback (`cb_odom`, `cb_scan`, `cb_initialpose`). O callback converte a mensagem em numpy, chama o objeto puro e publica. Nada de matemática solta no callback.
4. Métodos `publish_*` separados para montar as mensagens de saída.
5. `main()`: `rospy.init_node(...)`, instancia a classe, `rospy.spin()`. O controlador usa `rospy.Rate` num laço em vez de `spin`.

### Ligações do pacote

- `setup.py`: `generate_distutils_setup(packages=['pf_nav'], package_dir={'': 'src'})` (de `catkin_pkg.python_setup`).
- `CMakeLists.txt`: descomente `catkin_python_setup()` e liste os nós em `catkin_install_python(PROGRAMS scripts/... )`.
- Depois de `catkin_make` + `source devel/setup.bash`, os nós importam com `from pf_nav.particle_filter import ParticleFilter`.
- Parâmetros: no launch, `<rosparam file="$(find pf_nav)/config/pf.yaml" command="load"/>` dentro da tag `<node>`, para virarem `~parametros` privados do nó.
- Use um único `rng = np.random.default_rng(seed)` criado no nó e passado adiante. Com `seed` fixa como parâmetro, um experimento se repete igual.

### Ordem de implementação

1. `geometry.py` + teste (`wrap_angle(3π/2) == −π/2`).
2. `map_utils.py` + teste com uma grade feita à mão (uma parede, distâncias conhecidas).
3. `motion_model.py` + teste: com alfas = 0, aplicar o delta reproduz exatamente a odometria.
4. `sensor_model.py` + teste: no mapa de teste, uma partícula na pose certa tem log-peso maior que uma deslocada 0,5 m.
5. `resampling.py` + teste: pesos (0, 1, 0) → todos os índices iguais a 1.
6. `particle_filter.py`, depois `particle_filter_node.py` (Fases 2 e 3).
7. `controller.py` + teste, depois `go_to_point_node.py` (Fase 4).
8. `evaluator_node.py` e `analyze_results.py` (Fase 5).

Rode os testes com `python3 -m pytest test/` (`sudo apt install python3-pytest`). Use git desde o início e faça um commit ao fim de cada fase.

## Fase 0 — Workspace e pacote

Meta: um workspace novo com o pacote `pf_nav` na estrutura acima e um `sim.launch` que sobe o P3DX com LiDAR num mundo com paredes.

1. Confira o ambiente:
   - `rosversion -d` deve responder `noetic`; `gazebo --version` deve responder 11.x.
   - Se faltar algo: `sudo apt install ros-noetic-desktop-full`.
2. Instale as dependências do projeto:
   - `sudo apt install ros-noetic-slam-gmapping ros-noetic-map-server ros-noetic-amcl ros-noetic-teleop-twist-keyboard ros-noetic-gazebo-ros-pkgs python3-scipy python3-pytest python3-pandas python3-matplotlib`
3. Crie o workspace e o pacote:
   - `mkdir -p ~/pf_ws/src && cd ~/pf_ws/src`
   - `catkin_create_pkg pf_nav rospy std_msgs geometry_msgs nav_msgs sensor_msgs tf2_ros gazebo_msgs`
   - Crie as pastas e os arquivos vazios da árvore em "Organização do código", faça o `setup.py` e ajuste o `CMakeLists.txt`.
   - `cd ~/pf_ws && catkin_make && source devel/setup.bash` (ponha o `source` no `~/.bashrc`).
   - `git init` na pasta do pacote.
4. Traga o modelo do P3DX:
   - **Decidido no PC:** o modelo é o `urdf/p3dx.urdf` deste pacote (ver Apêndice A). Não há pacote externo para clonar.
   - Verifique se ele tem plugin de LiDAR (`libgazebo_ros_laser.so` ou similar) e plugin de acionamento diferencial (`libgazebo_ros_diff_drive.so`). Sem LiDAR, adicione um no URDF; o filtro depende dele.
5. Monte o mundo (`worlds/mundo.world`): uma sala ou corredor em L com 3–5 obstáculos colocados de forma assimétrica. Corredor reto e sala quadrada vazia confundem o filtro, porque vários lugares parecem iguais ao LiDAR. Dá para montar no editor do Gazebo (Edit → Building Editor) e salvar.
6. Escreva `launch/sim.launch`: `use_sim_time` = true, `gazebo_ros/empty_world.launch` com `world_name` apontando para o seu mundo, `robot_state_publisher` e `spawn_model` com o P3DX em (0, 0, 0).
7. Teste:
   - `roslaunch pf_nav sim.launch`
   - `rostopic list`: anote os nomes reais de odometria, scan e cmd\_vel e use `remap` nos launches se forem diferentes de `/odom`, `/scan`, `/cmd_vel`.
   - `rosrun teleop_twist_keyboard teleop_twist_keyboard.py` e dirija.
   - `rosrun tf view_frames` deve mostrar a cadeia `odom → base_link → laser` (o nome do frame do laser varia).

Pronto quando: o robô anda pelo teclado, `rostopic hz /scan` e `rostopic hz /odom` estão estáveis e o scan aparece no RViz encostando nas paredes.

## Fase 1 — Mapa conhecido

Meta: um `maps/mundo.pgm` + `maps/mundo.yaml` cujo referencial coincide com o mundo do Gazebo. O filtro não constrói mapa; ele só lê este.

Arquivo: `launch/mapping.launch` = inclui `sim.launch` + nó `slam_gmapping` + RViz. Assim o passo 1 e o 2 abaixo viram um comando só.

1. Suba a simulação com o robô em (0, 0, 0).
2. Rode o SLAM: `rosrun gmapping slam_gmapping scan:=/scan _base_frame:=base_link _odom_frame:=odom`.
3. Abra o RViz (Fixed Frame `map`, display Map em `/map`) e dirija devagar com o teleop até cobrir o ambiente inteiro.
4. Salve: `rosrun map_server map_saver -f $(rospack find pf_nav)/maps/mundo`.
5. Feche o gmapping. Daqui em diante o mapa vem do map\_server: `<node pkg="map_server" type="map_server" name="map_server" args="$(find pf_nav)/maps/mundo.yaml"/>`.
6. ~~Publique um TF estático `map → odom` identidade.~~ **Mudou (ver Apêndice A):** o próprio filtro publica `map → odom`, como o AMCL, para o RViz desenhar o robô na pose estimada.

Por que o (0, 0, 0) importa: o gmapping põe a origem do mapa onde o robô começou. Spawn na origem do Gazebo = frame `map` igual ao frame do mundo, e aí ground truth, pose estimada e goal ficam todos comparáveis sem conversão.

Pronto quando: `rostopic echo /map/info -n1` mostra `resolution: 0.05` (padrão) e o mapa no RViz bate com as paredes do Gazebo.

## Fase 2 — Nó do filtro de partículas

Meta: os módulos puros do filtro em `src/pf_nav/` e o nó `scripts/particle_filter_node.py`, que publica `/pf/pose` e `/pf/particles`. As partículas ficam num array numpy `P` de formato (N, 3) com colunas x, y, θ; os pesos em `w` de formato (N,). Tudo vetorizado: laço Python por partícula não roda em tempo real na VM. Os parâmetros citados abaixo vão todos em `config/pf.yaml`.

**Passo 2.1 — Mapa → campo de verossimilhança (uma vez só)**

Arquivo: `map_utils.py` → classe `OccupancyMap`. O campo de distâncias é calculado no construtor.

1. Assine `/map` e converta `data` para grade 2D (`reshape(height, width)`).
2. Monte uma máscara de obstáculos (valor 100) e calcule `scipy.ndimage.distance_transform_edt(~obst) * resolution`. Isso dá, para cada célula, a distância em metros até a parede mais próxima.
3. Guarde `origin.x`, `origin.y` e `resolution` para converter metros → índice: `i = int((y - oy)/res)`, `j = int((x - ox)/res)`.

**Passo 2.2 — Inicialização**

Arquivo: `particle_filter.py` → `init_gaussian` e `init_uniform` (esta usa `OccupancyMap.sample_free`).

1. Comece com N = 500 partículas numa gaussiana em torno da pose inicial conhecida (σ ≈ 0,1 m e 0,05 rad; **precisa ser menor que o `max_spread` do controlador**, ver Apêndice A). Pesos = 1/N.
2. Assine `/initialpose` (botão "2D Pose Estimate" do RViz) para reinicializar onde você clicar.
3. Depois que tudo funcionar: modo global, com partículas uniformes só nas células livres (valor 0). Isso vira experimento.

**Passo 2.3 — Predição (callback de `/odom`)**

Arquivo: `motion_model.py` → `odometry_delta` e `sample_motion_odometry`; `ParticleFilter.predict` só chama a segunda. O nó guarda a odometria anterior e calcula o delta.

1. Guarde a pose de odometria anterior. A cada mensagem, calcule o deslocamento como três números: δrot1, δtrans, δrot2.
2. Aplique em cada partícula com ruído (modelo de odometria do Thrun, *Probabilistic Robotics*, cap. 5), usando quatro parâmetros α1…α4. Comece com 0,05 e ajuste.
3. Normalize θ para \[−π, π\] sempre: `np.arctan2(np.sin(t), np.cos(t))`.

**Passo 2.4 — Correção (callback de `/scan`)**

Arquivo: `sensor_model.py` → `LikelihoodFieldModel.log_likelihood`. A seleção de feixes e o limiar de movimento ficam no nó; o modelo só recebe os feixes já filtrados.

1. Só corrija se o robô andou mais que \~0,05 m ou girou mais que \~0,1 rad desde a última correção. Parado, a correção repetida colapsa as partículas.
2. Use um subconjunto de feixes (\~30, igualmente espaçados). Descarte `inf`, `nan` e leituras ≥ `range_max`.
3. Leia uma vez a posição do laser em relação a `base_link` via `tf` (`lookup_transform`). Para cada partícula e cada feixe, o ponto final no mundo é a pose da partícula + offset do laser + `r·(cos, sin)` do ângulo `θ + angle_min + k·angle_increment`.
4. Pegue a distância de cada ponto final no campo da 2.1 (ponto fora do mapa = distância máxima).
5. Peso por feixe: `z_hit·exp(−d²/2σ²) + z_rand`, com σ ≈ 0,1–0,2 m, z\_hit ≈ 0,9 e z\_rand ≈ 0,1. Some os **logs** dos feixes para cada partícula. Depois `w = exp(logw − logw.max())` e normalize.

**Passo 2.5 — Reamostragem**

Arquivo: `resampling.py` → `effective_sample_size` e `systematic_resample`; `ParticleFilter.resample_if_needed` usa os dois.

1. Calcule N\_eff = 1/Σw². Reamostre só se N\_eff < N/2.
2. Use reamostragem sistemática (low variance): um número aleatório só, N ponteiros igualmente espaçados sobre a soma acumulada dos pesos (`np.searchsorted`). Depois, pesos = 1/N.
3. Contra empobrecimento: um ruído pequeno nas partículas reamostradas, ou alguns % de partículas aleatórias.

**Passo 2.6 — Estimativa e publicação**

Arquivo: `particle_filter.py` → `estimate` e `spread`; a publicação fica no nó.

1. x̂ e ŷ = média ponderada. θ̂ = `atan2(Σw·sin θ, Σw·cos θ)` (média de ângulos direta dá errado perto de ±π).
2. Publique `/pf/pose` (frame `map`, stamp = o do scan) e `/pf/particles` como PoseArray.
3. Exponha N, α, σ e os limiares como `rospy.get_param('~...')` para trocar no launch sem mexer no código. Os experimentos dependem disso.

**Passo 2.7 — O nó `particle_filter_node.py`**

1. `__init__`: lê `~n_particles`, `~alphas`, `~sigma_hit`, `~z_hit`, `~z_rand`, `~n_beams`, `~update_min_d`, `~update_min_a`, `~init_pose`, `~init_std`, `~seed`.
2. Espera `/map`, monta `OccupancyMap` e `LikelihoodFieldModel`.
3. Lê o TF `base_link → laser` uma vez com `tf2_ros.Buffer` + `lookup_transform` e guarda (x, y, θ) do laser.
4. Cria o `ParticleFilter`, chama `init_gaussian` e publica as partículas iniciais.
5. `cb_odom`: converte para (x, y, θ), calcula o delta, chama `predict`, acumula distância e giro desde a última correção.
6. `cb_scan`: se o acumulado passou dos limiares, seleciona os feixes, chama `update` e `resample_if_needed`, zera o acumulado. Sempre publica pose e partículas.
7. `cb_initialpose`: chama `init_gaussian` na pose clicada.
8. Meça o tempo de `update` com `time.perf_counter()` e publique em log; isso alimenta o experimento 4.

Arquivo de launch: `localization.launch` = `sim.launch` + `map_server` + `particle_filter_node` (que publica o TF `map → odom`) (com `config/pf.yaml`) + RViz com `rviz/pf.rviz` (displays Map, LaserScan, PoseArray `/pf/particles`, Pose `/pf/pose`).

Pronto quando: no RViz a nuvem de partículas encolhe com o movimento e acompanha o modelo do robô.

## Fase 3 — Validar o filtro antes de controlar

Meta: provar que a localização funciona com o robô dirigido pelo teclado, sem controlador nenhum ainda.

O avaliador também republica a pose real como `/ground_truth/pose` (PoseStamped, frame `map`). Esse tópico só serve para ajustar o controlador na Fase 4 e como linha de base no experimento 2. Feche o arquivo CSV em `rospy.on_shutdown` para não perder as últimas linhas.

1. Crie `scripts/evaluator_node.py`: assina `/gazebo/model_states`, acha o índice do P3DX em `name` e guarda a pose real. Assina `/pf/pose` e, a cada estimativa, grava em CSV: tempo, x, y, θ estimados, x\*, y\*, θ\* reais.
2. Grave uma volta padrão num bag: `rosbag record /odom /scan /tf /tf_static /gazebo/model_states -O volta1.bag`. Reproduzir o mesmo bag (`rosbag play --clock`) garante que todos os testes veem os mesmos dados.
3. Rode o filtro sobre o bag e confira no RViz: nuvem convergindo, seta da estimativa colada no robô.
4. Rode o AMCL sobre o mesmo bag e mesmo mapa (`rosrun amcl amcl scan:=/scan _odom_model_type:=diff`). O evaluator também registra a pose do `/amcl_pose`. Isso dá o termo de comparação para o relatório.
5. Ajuste α (movimento) e σ (sensor) até o erro ficar estável. Sintoma de α pequeno demais: a nuvem colapsa e perde o robô numa curva. Sintoma de σ pequeno demais: a estimativa pula.

Pronto quando: o erro de posição fica abaixo de \~0,1–0,15 m na maior parte da volta (é um alvo razoável; ajuste para o que seu mapa permitir).

## Fase 4 — Go-to-point e seguimento de caminho com a pose do filtro

Meta: `src/pf_nav/controller.py` (classes `GoToPointController` e `PathFollowingController`, matemática pura) e `scripts/go_to_point_node.py`, que lê a pose estimada e publica `/cmd_vel`.

**Passo 4.1 — A lei de controle (`controller.py`)**

O P3DX é um robô diferencial: você comanda velocidade linear v e angular ω pelo `/cmd_vel` e o plugin do Gazebo converte em velocidade das rodas. Escreva o erro em coordenadas polares em relação ao goal:

```latex
\rho = \sqrt{(x_g-\hat{x})^2+(y_g-\hat{y})^2}, \qquad \alpha = \operatorname{wrap}\big(\operatorname{atan2}(y_g-\hat{y},\, x_g-\hat{x}) - \hat{\theta}\big)
```

```latex
v = \operatorname{sat}\big(k_\rho\, \rho \cos\alpha,\; 0,\; v_{max}\big), \qquad \omega = \operatorname{sat}\big(k_\alpha\, \alpha,\; -\omega_{max},\; \omega_{max}\big)
```

1. `compute(pose, goal)` devolve (v, ω, chegou). Se ρ < `tol`, devolve (0, 0, True).
2. O `cos α` reduz a velocidade quando o robô não está apontado para o goal. Limitar v em ≥ 0 faz o robô girar no lugar quando o goal está atrás (|α| > π/2), em vez de dar ré.
3. Valores atuais em `config/controller.yaml`: kρ = 0,5, kα = 1,5, v\_max = 0,15 m/s, ω\_max = 1,0 rad/s, tol = 0,10 m e lookahead = 0,35 m. Ajuste velocidade e lookahead com cuidado perto de paredes.
4. Opcional, se o professor pedir orientação final: acrescente β = −θ̂ − α + θ\_g e use ω = kα·α + kβ·β (lei de Siegwart, *Introduction to Autonomous Mobile Robots*, cap. 3). Estabilidade exige kρ > 0, kβ < 0 e kα − kρ > 0.
5. `test_controller.py`: goal à frente → v > 0 e ω ≈ 0; goal à esquerda → ω > 0; goal atrás → v = 0; na tolerância → chegou = True.

**Passo 4.2 — Publicar a dispersão no filtro**

No `particle_filter_node`, publique `ParticleFilter.spread()` em `/pf/spread` (geometry\_msgs/Vector3: x = σx, y = σy, z = σθ). O controlador usa isso para saber se a estimativa já é confiável.

**Passo 4.3 — O nó `go_to_point_node.py`**

1. Parâmetros: ganhos e limites do YAML, `~pose_topic` (padrão `/pf/pose`), `~rate` (10 Hz), `~pose_timeout` (0,5 s), `~max_spread` (0,15 m).
2. Subscribers: pose (guarda a última e seu tempo), `/goal` (PoseStamped; guarda e muda o estado para indo), `/pf/spread`.
3. Três estados: `AGUARDANDO` (sem goal ou filtro ainda espalhado), `INDO`, `CHEGOU`. Guarde o estado numa variável e logue cada transição.
4. Laço principal com `rospy.Rate`:
   - Pose mais velha que `pose_timeout`, ou sem goal → publica `Twist()` zerado.
   - `AGUARDANDO` e σx, σy < `max_spread` → vai para `INDO`.
   - `INDO` → chama `compute`; publica v e ω; se chegou, publica zero e vai para `CHEGOU`.
5. `rospy.on_shutdown` publica `Twist()` zerado, para o robô não continuar andando quando você der Ctrl+C.
6. Publique também um `/goal_reached` (std\_msgs/Bool) ou um log com tempo e erro final. O avaliador usa isso no experimento 2.

**Passo 4.4 — Ajustar e integrar**

1. Primeiro rode o controlador com `pose_topic:=/ground_truth/pose`. Assim você ajusta os ganhos sem o erro do filtro misturado: sem oscilação perto do goal, sem curvas largas demais.
2. Depois troque para `/pf/pose` sem mexer nos ganhos. A diferença de comportamento entre os dois é resultado do relatório.
3. `full.launch` = `localization.launch` + `go_to_point_node` (com `config/controller.yaml`) + `evaluator_node`.
4. Mande o goal: `rostopic pub -1 /goal geometry_msgs/PoseStamped '{header: {frame_id: map}, pose: {position: {x: 2.0, y: 1.0}, orientation: {w: 1.0}}}'`, ou pela ferramenta "2D Nav Goal" do RViz com o tópico dela mudado para `/goal`.

**Passo 4.5 — Driving Along a Path (Pure Pursuit)**

Use este modo para acompanhar continuamente uma rota de waypoints. Diferentemente do modo `/goal`, o Pure Pursuit segue a lista `route` do YAML e não para em cada waypoint.

1. Edite `config/controller.yaml` e defina `route` como uma lista não vazia de coordenadas `[x, y]` no frame `map`. Para a rota G4, começando no spawn `(0, 0)`, use:

   ```yaml
   lookahead: 0.35
   route: [[0.0, 0.0], [3.3, 4.5], [3.3, 5.6], [3.3, 8.8]]
   ```

   Os waypoints devem formar um caminho livre de obstáculos. Pure Pursuit é um controlador de seguimento, não um planejador nem um detector de colisão. `lookahead` maior suaviza a trajetória, mas pode cortar cantos; menor acompanha curvas mais de perto.

2. Salve o YAML e inicie ou reinicie o projeto no WSL:

   ```bash
   source /opt/ros/noetic/setup.bash
   cd ~/pf_ws
   source devel/setup.bash
   roslaunch pf_nav full.launch
   ```

   O launch carrega `config/controller.yaml` ao iniciar o nó. Alterar a rota com o nó rodando não atualiza a rota já carregada; reinicie o launch após editar o arquivo.

3. **Não publique um goal em `/goal` enquanto estiver testando Pure Pursuit.** O callback de `/goal` substitui a rota ativa e muda o controlador para go-to-point, que tenta chegar ao ponto em linha reta.

4. Em outro terminal, confira os comandos e o progresso:

   ```bash
   source /opt/ros/noetic/setup.bash
   source ~/pf_ws/devel/setup.bash
   rostopic echo /cmd_vel
   ```

   O nó publica `goal_reached: true` ao atingir o waypoint final. Os tópicos `/pf/pose`, `/pf/particles` e `/pf/spread` ajudam a acompanhar a localização.

Pronto quando: o robô acompanha uma rota Pure Pursuit usando só `/pf/pose`, chega ao ponto final e nenhum nó além do avaliador lê `/gazebo/model_states`.

## Fase 5 — Experimentos e métricas

Meta: CSVs em `results/` e um script de análise (pandas + matplotlib) que gera os gráficos do relatório.

| # | Experimento | O que varia | O que medir |
| --- | --- | --- | --- |
| 1 | Localização | Nada; volta padrão do bag | Erro de posição × tempo, RMSE; seu filtro vs AMCL |
| 2 | Go-to-point | Pose real vs pose do filtro no controlador | Erro final no goal, tempo até chegar, trajetória real sobreposta ao mapa |
| 3 | Robustez | Ruído extra na odometria (gaussiano somado no seu código) e no scan | RMSE e erro final para 2–3 níveis de ruído |
| 4 | Nº de partículas | N = 100, 500, 1000 | RMSE e tempo médio por atualização (`time.perf_counter()` no callback) |
| 5 (opcional) | Localização global | Inicialização uniforme | Tempo até convergir, taxa de sucesso |

Para o experimento 2 com pose real, basta um parâmetro `~pose_topic` no controlador. Aponte para um tópico que o evaluator republica a partir do Gazebo. É a única exceção à regra de não usar ground truth, e serve só de linha de base.

Métricas:

```latex
e_i = \sqrt{(\hat{x}_i - x_i^*)^2 + (\hat{y}_i - y_i^*)^2}
```

```latex
\mathrm{RMSE} = \sqrt{\frac{1}{n}\sum_{i=1}^{n} e_i^2}
```

Rode cada configuração 3–5 vezes (o filtro é aleatório) e reporte média e desvio-padrão. Sem isso, a diferença entre 500 e 1000 partículas pode ser só sorte.

## Armadilhas comuns

| Sintoma | Causa provável | Correção |
| --- | --- | --- |
| Estimativa gira ao contrário ou o scan aparece espelhado | Offset/orientação do laser ignorados | Use o TF `base_link → laser` lido no passo 2.4 |
| Erro salta perto de θ = ±π | Ângulo sem normalizar ou média aritmética de ângulos | `atan2(sin, cos)` em toda soma e na média |
| Todos os pesos viram 0 ou NaN | Produto de muitas probabilidades pequenas | Some logs e subtraia o máximo antes do `exp` |
| Nuvem vira um ponto e perde o robô | Correção com o robô parado, ou α pequeno demais | Limiar de movimento (2.4) e α maior |
| Filtro atrasa e o robô oscila | Callback lento na VM | Menos feixes, numpy vetorizado, N menor |
| Estimativa boa mas erro grande vs Gazebo | Frame `map` deslocado do mundo | Refaça o mapa com spawn em (0, 0, 0) |
| Mensagens com tempo estranho / TF extrapolation | `use_sim_time` desligado | `use_sim_time` true e `rosbag play --clock` |

## Checklist de entrega

- [ ] Pacote `pf_nav` compila e `full.launch` sobe tudo com um comando
- [ ] Mapa salvo e alinhado ao mundo do Gazebo
- [ ] Filtro publica `/pf/pose` e `/pf/particles`; parâmetros vindos do launch
- [ ] Controlador usa apenas `/pf/pose`
- [ ] Evaluator grava CSV com pose estimada e real
- [ ] Experimentos 1–4 rodados com repetições; gráficos gerados
- [ ] Gravação de tela do RViz com a nuvem convergindo e o robô chegando ao goal
- [ ] `python3 -m pytest test/` passa sem falhas

---

## Apêndice A — Decisões tomadas no PC (Windows)

O desenvolvimento acontece no PC pessoal (Windows, venv Python 3.8 com as mesmas versões de bibliotecas do Ubuntu 20.04) e a execução real acontece na VM. Este apêndice registra o que foi decidido aqui e que muda algo no roteiro acima.

**Layout do repositório.** A raiz do repositório git **é** o pacote `pf_nav`, ou seja, ela corresponde a `~/pf_ws/src/pf_nav` na VM. Por isso não se usa `catkin_create_pkg`: `package.xml`, `CMakeLists.txt` e `setup.py` são escritos à mão e já vêm no repositório.

**Arquivos extras que não estão na árvore original:**

| Arquivo | Para quê |
| --- | --- |
| `.gitattributes` | Força fim de linha LF. Sem ele, os scripts dão `python3\r: No such file` na VM |
| `.gitignore` | Ignora `.venv/`, caches do Python e `*.bag` |
| `requirements-dev.txt` | Versões do venv do PC (numpy 1.17.4, scipy 1.3.3, pandas 0.25.3, matplotlib 3.1.2) |
| `test/conftest.py` | Faz o `pytest` achar `src/pf_nav` sem catkin. Funciona igual na VM |
| `tools/world_geometry.py` | **Fonte única** da geometria do mundo: gera `worlds/mundo.world` e alimenta o mini-simulador do PC |

**Testes no PC:** `.\.venv\Scripts\python.exe -m pytest test/`

**Bit executável dos nós:** depois de criar cada script em `scripts/`, rode uma vez `git add <arquivo>` e `git update-index --chmod=+x <arquivo>`. Para conferir, `git ls-files -s scripts/` deve mostrar `100755`.

### Mudança em relação ao Passo 2.7: predict só no cb_scan

O roadmap manda o `cb_odom` chamar `predict` a cada mensagem. Mudamos: o `cb_odom` só guarda a odometria mais recente, e o `cb_scan`, quando o robô andou ≥ `update_min_d` ou girou ≥ `update_min_a` desde a última correção, chama `predict` **uma vez** com o movimento acumulado, e em seguida `update` e `resample_if_needed`.

Motivo: o ruído do modelo de odometria é proporcional ao passo, e ruídos independentes somam pela raiz. Com `/odom` a ~50 Hz, 1 m andado em 125 passos de 8 mm espalharia a nuvem ~11× menos do que 1 passo de 1 m com os mesmos α. O filtro ficaria confiante demais, e o α ajustado dependeria da frequência do `/odom`. É assim que o AMCL do ROS faz. Efeito colateral aceito: entre correções (< 5 cm), a nuvem fica parada.

### Mudança em relação à Fase 1, item 6: o filtro publica o TF map → odom

Com o TF estático (identidade), o RViz desenhava o robô e o laser **na pose da odometria**. No primeiro teste na VM, a odometria derivou (principalmente depois de o robô bater na parede: as rodas patinam e o encoder conta movimento que não houve), e o robô e o laser no RViz se descolaram do mapa, **enquanto a seta do filtro continuava junto da pose real**. O filtro estava certo; a visualização é que enganava.

Agora o nó publica `map → odom = estimativa ∘ odometria⁻¹` (`geometry.map_to_odom`). O RViz passa a desenhar o robô e o laser na pose estimada, e a leitura fica direta: **laser em cima das paredes do mapa = filtro certo**. No `amcl.launch`, o filtro não publica (`publish_tf: false`), porque lá quem publica é o AMCL.

### Nuvem inicial menor que o limite do controlador

No primeiro teste do go-to-point na VM, apareceu um travamento: o controlador só sai de AGUARDANDO quando o espalhamento do filtro fica abaixo de `max_spread` (0,15 m), a nuvem nascia com 0,20 m (`init_std`), e o filtro só encolhe a nuvem com o robô andando. Um esperava o outro. Corrigido baixando o `init_std` para `[0.1, 0.1, 0.05]` (o robô sempre nasce exatamente na origem) e a incerteza inicial do AMCL para o mesmo valor, para a comparação do exp. 1 continuar justa. O `max_spread` continua como freio de segurança. Um teste (`test_urdf.py`) impede que o problema volte.

### Observações para o ajuste (Fase 3)

- **Ré no teleop espalha a nuvem.** O modelo de odometria representa a ré como "gira 180°, anda, gira 180°". Como o ruído é proporcional ao giro, trechos de ré no bag espalham muito mais a nuvem. Evite ré ao gravar a volta padrão, ou trate o caso no `odometry_delta` se precisar.
- **Empobrecimento.** No ciclo simulado dos testes (laser perfeito, σ = 0,1), houve um caso de nuvem com 1 mm de espalhamento e 6 cm de erro: confiante demais. Se acontecer com dados reais, aumente o `sigma_hit` ou implemente o item 3 do Passo 2.5 (injetar alguns % de partículas com `sample_free` depois da reamostragem). Isso não foi implementado de propósito.

### O robô (`urdf/p3dx.urdf`)

O roadmap supunha um modelo do P3DX fornecido pelo professor, o que não aconteceu. Escrevemos um URDF próprio, simplificado, com as dimensões do P3DX real:

| Item | Valor |
| --- | --- |
| Rodas | Ø 195 mm, separação 0,33 m, mais a roda louca atrás |
| Corpo | 0,42 × 0,26 × 0,18 m, ~9 kg no total |
| Frames | `base_footprint` (chão) → `base_link` (eixo) → `laser` (0,13 m à frente, ~0,27 m do chão) |
| Laser | 270° (−135° a +135°), 541 feixes, 0,1 a 8 m, ruído gaussiano de 1 cm, 10 Hz, tipo `ray` (CPU, não precisa de GPU na VM) |
| Acionamento | plugin `diff_drive`: `/cmd_vel` → rodas; publica `/odom` a 50 Hz e o TF `odom → base_footprint` |
| Odometria | `odometrySource: encoder`, integrando as rodas, então **acumula erro**. O padrão do plugin (`world`) copiaria a pose perfeita do Gazebo, e aí o filtro não teria o que corrigir |

Com isso, os nomes padrão de todos os launches e nós (`odom`, `scan`, `cmd_vel`, `base_link`, `laser`, `p3dx`) já são os certos. O teste `test/test_urdf.py` garante que continuem batendo.

### O mundo (`worlds/mundo.world`)

L de 12 × 12 m, robô nascendo em (0, 0, 0) virado para +x. Não edite o `.world` à mão: altere `tools/world_geometry.py` e rode `python tools/world_geometry.py`.

| Cenário difícil | Onde | O que testa |
| --- | --- | --- |
| Corredor sem feições (2 × 5 m) | x −2..0, y 5..10 | Ambiguidade ao longo do corredor; a nuvem tende a se esticar |
| Porta estreita (1,2 m) | x = 5, y 1,0..2,2 | Mudança brusca do scan; o go-to-point precisa de waypoints |
| Passagem para a sala norte (1,5 m) e caixa girada 30° | y = 5, x 2,5..4; B2 em (2, 8) | Folga pequena (~0,3 m) entre robô e caixa |
| Pilares finos (r = 0,15 m) | C1 (−1,2; 2,5), C2 (7; 0), C3 (8,5; 1,8) | Marcos fracos no campo de verossimilhança |
| Sala leste grande e quase vazia | x 5..10, y −2..4 | Poucas paredes ao alcance do laser |

Goals sugeridos (o controlador anda em linha reta, por isso G2 e G4 precisam de waypoints e a "extensão opcional" da Fase 4 deixa de ser opcional):

| Goal | Ponto | Waypoints |
| --- | --- | --- |
| G1 fácil | (3,0; 1,5) | — |
| G2 porta | (8,5; 0,5) | (4,3; 1,6) → (5,7; 1,6) |
| G3 corredor | (−1,0; 9,0) | — |
| G4 sala norte | (3,3; 8,8) | (3,3; 4,5) → (3,3; 5,6) |

---

## Apêndice B — O que executar na VM

Marque cada item conforme for fazendo e anote os valores descobertos na tabela do fim.

**Preparar o ambiente (uma vez)**

- [ ] `rosversion -d` → `noetic`; `gazebo --version` → 11.x
- [ ] `sudo apt install git ros-noetic-slam-gmapping ros-noetic-map-server ros-noetic-amcl ros-noetic-teleop-twist-keyboard ros-noetic-gazebo-ros-pkgs python3-scipy python3-pytest python3-pandas python3-matplotlib`
- [ ] `mkdir -p ~/pf_ws/src`
- [ ] Levar o repositório para a VM: `git clone https://github.com/phellipeduarte/pf_nav.git ~/pf_ws/src/pf_nav`. Depois, para pegar atualizações feitas no PC: `cd ~/pf_ws/src/pf_nav && git pull`. Sem internet na VM, a alternativa é `git bundle create pf_nav.bundle --all` no PC, copiar pela pasta compartilhada do VirtualBox e rodar `git clone pf_nav.bundle ~/pf_ws/src/pf_nav`.
- [ ] `cd ~/pf_ws && catkin_make && source devel/setup.bash`, e pôr `source ~/pf_ws/devel/setup.bash` no `~/.bashrc`
- [ ] `cd ~/pf_ws/src/pf_nav && python3 -m pytest test/` → os mesmos testes do PC passam

**Conferir se nada se perdeu na passagem Windows → Linux**

- [ ] `ls -l scripts/` → os nós aparecem como `-rwxr-xr-x`
- [ ] `grep -rl $'\r' scripts src launch config` → não imprime nada (sem CRLF)

**Fase 0 — simulação**

- [ ] O robô aparece no Gazebo apoiado nas rodas e na roda louca (não afunda nem tomba); `rostopic list` mostra `/odom`, `/scan` e `/cmd_vel`
- [ ] `roslaunch pf_nav sim.launch`: o mundo em L abre e o robô aparece em (0, 0) virado para +x, sem encostar em nada
- [ ] Preencher a tabela abaixo (`rostopic list`, `rostopic echo -n1 /scan`, `rosrun tf view_frames`)
- [ ] Ajustar os `remap` dos launches com os nomes reais
- [ ] Teleop: `rosrun teleop_twist_keyboard teleop_twist_keyboard.py`; atravessar a porta e entrar no corredor
- [ ] `rostopic hz` do scan e da odometria estáveis; no RViz, o scan encosta nas paredes

**Fase 1 — mapa**

- [ ] No `mapping.launch`, passar ao `slam_gmapping` os parâmetros `xmin: -3, ymin: -3, xmax: 11, ymax: 11, delta: 0.05`. O padrão do gmapping é ±100 m (4000 × 4000 células = 16 milhões), o que deixa o campo de distâncias do `OccupancyMap` lento e pesado na VM. Com os limites acima, o mapa fica com ~280 × 280 células.
- [ ] Depois do `map_saver`, conferir em `maps/mundo.yaml`: `resolution: 0.05` e o terceiro valor de `origin` (o yaw) igual a 0. O `OccupancyMap` supõe origem sem rotação.

**Ajustar nos launches antes de rodar** (com os valores da tabela abaixo)

- [ ] Se os tópicos não forem `odom`, `scan` e `cmd_vel`: passe `odom_topic:=...`, `scan_topic:=...`, `cmd_vel_topic:=...` na linha do `roslaunch`, ou troque o `default` desses `arg` nos launches
- [ ] Se o frame da base não for `base_link`: `base_frame` no `config/pf.yaml` e o `arg base_frame` do `mapping.launch` e do `amcl.launch`
- [ ] `robot_name` (nome no `/gazebo/model_states`) no `amcl.launch` e no `full.launch`
- [ ] Montar no RViz os displays (Map `/map`, LaserScan, PoseArray `/pf/particles`, Pose `/pf/pose`, RobotModel), Fixed Frame `map`, e salvar em `rviz/pf.rviz`. Até lá, o RViz abre vazio

**Como rodar cada fase**

| Fase | Comando |
| --- | --- |
| 0 | `roslaunch pf_nav sim.launch`, e em outro terminal `rosrun teleop_twist_keyboard teleop_twist_keyboard.py` |
| 1 | `roslaunch pf_nav mapping.launch` + teleop; ao terminar: `rosrun map_server map_saver -f $(rospack find pf_nav)/maps/mundo` |
| 2 | `roslaunch pf_nav localization.launch` + teleop (a nuvem deve encolher e acompanhar o robô) |
| 3: gravar a volta | com a Fase 0 rodando: `rosbag record /odom /scan /tf /tf_static /gazebo/model_states -O volta1.bag` (sem ré, ver Apêndice A) |
| 3: filtro sobre o bag | `roslaunch pf_nav localization.launch sim:=false` e depois `rosbag play --clock volta1.bag` |
| 3: filtro × AMCL (exp. 1) | `roslaunch pf_nav amcl.launch csv_path:=$(rospack find pf_nav)/results/exp1_s0.csv` e depois `rosbag play --clock volta1.bag`. Repita trocando `seed` no `pf.yaml` |
| 4 | `roslaunch pf_nav full.launch` e mandar o goal (comando no topo do `full.launch`) ou configurar `route` no `controller.yaml` para acompanhar uma rota com Pure Pursuit |
| 4: linha de base (exp. 2) | `roslaunch pf_nav full.launch pose_topic:=ground_truth/pose wait_spread:=false` |
| 5: análise (roda no PC ou na VM, sem ROS) | `python3 scripts/analyze_results.py results/exp1_*.csv --map maps/mundo.yaml --out results/figuras` (no exp. 2, acrescente `--goal X Y`). Nomeie as repetições com `_s<seed>` no fim (ex.: `exp4_N100_s0.csv`) para o script agrupar e calcular média ± desvio |

Sempre rode `catkin_make` e `source devel/setup.bash` depois de um `git pull` que traga arquivos novos em `scripts/` ou mudanças no `CMakeLists.txt`.

**Valores descobertos na VM** (preencher e trazer de volta para o PC: eles configuram o mini-simulador e os YAMLs)

| Item | Valor |
| --- | --- |
| Tópico de odometria | |
| Tópico do scan | |
| Tópico de cmd\_vel | |
| Frame da base (`base_link`?) | |
| Frame do laser | |
| Offset do laser em relação à base (x, y, θ) | |
| `angle_min`, `angle_max`, `angle_increment` | |
| `range_min`, `range_max` | |
| Nº de feixes por scan | |
| Frequência do `/scan` e do `/odom` (Hz) | |
| Nome do robô em `/gazebo/model_states` | |
