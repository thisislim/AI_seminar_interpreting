# Probe
`probe` offers GPT model probing to find alignment scores and matrices from hidden states, 
helping interpret neural network representations.


## `hidden_probe.py`
probes from last layer's hidden state `(bsz, seq_len, embedding_dimension)`

### Usage
```bash
python -m hidden_probe config/probing.yaml --task="hsmful"
```

<!-- | Option1 | Class Name  | Type | target |
|--------|------------- |------|-------------|
| `scf`  | `ScrFCProbe` | Fully Connected | score  |
| `maf`  | `MatFCProbe` | Fully Connected | matrix |
| `sca`  | `ScrATProbe` | Attention-Like  | score  |
| `maa`  | `MatATProbe` | Attention-Like  | matrix | -->
just concatenate option1 and option2 as task
<table>
  <tr>
    <th style="border-left: 2px solid black; padding: 8px;">Option 1</th>
    <th style="border-left: 1px solid black; padding: 8px;">Name</th>
    <th style="border-left: 1px solid black; padding: 8px;">Type</th>
    <th style="border-left: 1px solid black; padding: 8px;">target</th>
    <th style="border-left: 3px solid black; padding: 8px;">Option 2</th>
    <th style="border-left: 3px solid black; padding: 8px;">desc</th>
  </tr>
  <tr>
    <td style="border-left: 2px solid black; padding: 8px;"><code>hsm</code></td>
    <td style="border-left: 1px solid black; padding: 8px;"><code>Hidden2ScrMLP</code></td>
    <td style="border-left: 1px solid black; padding: 8px;">MLP</td>
    <td style="border-left: 1px solid black; padding: 8px;">score</td>
    <td style="border-left: 2px solid black; padding: 8px;"><code>ful</code></td>
    <td style="border-left: 1px solid black; padding: 8px;">use full hidden state</td>
  </tr>
  <tr>
    <td style="border-left: 2px solid black; padding: 8px;"><code>hmm</code></td>
    <td style="border-left: 1px solid black; padding: 8px;"><code>Hidden2MatMLP</code></td>
    <td style="border-left: 1px solid black; padding: 8px;">MLP</td>
    <td style="border-left: 1px solid black; padding: 8px;">matrix</td>
    <td style="border-left: 2px solid black; padding: 8px;"><code>seq</code></td>
    <td style="border-left: 1px solid black; padding: 8px;">use sequence region hidden state</td>
  </tr>
  <tr>
    <td style="border-left: 2px solid black; padding: 8px;"><code>hsa</code></td>
    <td style="border-left: 1px solid black; padding: 8px;"><code>Hidden2ScrAtl</code></td>
    <td style="border-left: 1px solid black; padding: 8px;">Attention-Like</td>
    <td style="border-left: px solid black; padding: 8px;">score</td>
  </tr>
  <tr>
    <td style="border-left: 2px solid black; padding: 8px;"><code>hma</code></td>
    <td style="border-left: 1px solid black; padding: 8px;"><code>Hidden2MatAtl</code></td>
    <td style="border-left: 1px solid black; padding: 8px;">Attention-Like</td>
    <td style="border-left: 1px solid black; padding: 8px;">matrix</td>
  </tr>
</table>

## `gram_probe.py` 
probes from gram matrix of hidden state `H @ H.T`

### Usage
```bash
python -m gram_probe config/probing.yaml --task="gmfqtr"
```

concatenate option1 and option2 as task

<table>
  <tr>
    <th style="border-left: 2px solid black; padding: 8px;">Option 1</th>
    <th style="border-left: 1px solid black; padding: 8px;">Name</th>
    <th style="border-left: 1px solid black; padding: 8px;">Type</th>
    <th style="border-left: 1px solid black; padding: 8px;">target</th>
    <th style="border-left: 3px solid black; padding: 8px;">Option 2</th>
    <th style="border-left: 3px solid black; padding: 8px;">desc</th>
  </tr>
  <tr>
    <td style="border-left: 2px solid black; padding: 8px;"><code>gmr</code></td>
    <td style="border-left: 1px solid black; padding: 8px;"><code>Gram2MatRes</code></td>
    <td style="border-left: 1px solid black; padding: 8px;">CNN</td>
    <td style="border-left: 1px solid black; padding: 8px;">matrix</td>
    <td style="border-left: 2px solid black; padding: 8px;"><code>qtr</code></td>
    <td style="border-left: 1px solid black; padding: 8px;">use quarter of gram matrix</td>
  </tr>
  <tr>
    <td style="border-left: 2px solid black; padding: 8px;"><code>gmf</code></td>
    <td style="border-left: 1px solid black; padding: 8px;"><code>Gram2MatMLP</code></td>
    <td style="border-left: 1px solid black; padding: 8px;">MLP</td>
    <td style="border-left: 1px solid black; padding: 8px;">matrix</td>
    <td style="border-left: 2px solid black; padding: 8px;"><code>ful</code></td>
    <td style="border-left: 1px solid black; padding: 8px;">use full gram matrix</td>
  </tr>
</table>


<!-- | Option | Class Name  | Type | Description |
|--------|-------------|------|-------------|
| `scf`  | `ScrFCProbe` | Fully Connected | Outputs alignment **score** using a fully connected probe |
| `maf`  | `MatFCProbe` | Fully Connected | Outputs alignment **matrix** using a fully connected probe |
| `sca`  | `ScrATProbe` | Attention-Like  | Outputs alignment **score** using an attention-like mechanism |
| `maa`  | `MatATProbe` | Attention-Like  | Outputs alignment **matrix** using an attention-like mechanism |
| `reh`  | `MatResProbe` | ResNet-Based    | Probes **hidden states** using a ResNet structure |
| `rea`  | `MatResProbe` | ResNet-Based    | Probes **attention** using a ResNet structure | -->

## `path_probe.py` 
probes to find align path from hidden state or `H @ H.T` or Probe whether a position is a gap("-")

### Align Path Probing Usage
```bash
python -m path_probe config/probing.yaml --task="hmfqtr" --input_type=hidden --probe_dash=False
```


concatenate option1 and option2 as task

<table>
  <tr>
    <th style="border-left: 2px solid black; padding: 8px;">Input</th>
    <th style="border-left: 2px solid black; padding: 8px;">Option 1</th>
    <th style="border-left: 1px solid black; padding: 8px;">Name</th>
    <th style="border-left: 1px solid black; padding: 8px;">Type</th>
    <th style="border-left: 1px solid black; padding: 8px;">target</th>
    <th style="border-left: 3px solid black; padding: 8px;">Option 2</th>
    <th style="border-left: 1px solid black; padding: 8px;">desc</th>
  </tr>
  <tr>
    <td style="border-left: 2px solid black; padding: 8px;"><code>H@H.T</code></td>
    <td style="border-left: 2px solid black; padding: 8px;"><code>gmr</code></td>
    <td style="border-left: 1px solid black; padding: 8px;"><code>Gram2MatRes</code></td>
    <td style="border-left: 1px solid black; padding: 8px;">CNN</td>
    <td style="border-left: 1px solid black; padding: 8px;">matrix</td>
    <td style="border-left: 2px solid black; padding: 8px;"><code>qtr</code></td>
    <td style="border-left: 1px solid black; padding: 8px;">use quarter of gram matrix</td>
  </tr>
  <tr style="border-bottom: 2px solid black; padding: 8px;">
    <td style="border-left: 2px solid black; padding: 8px;"></td>
    <td style="border-left: 2px solid black; padding: 8px;"><code>gmf</code></td>
    <td style="border-left: 1px solid black; padding: 8px;"><code>Gram2MatMLP</code></td>
    <td style="border-left: 1px solid black; padding: 8px;">MLP</td>
    <td style="border-left: 1px solid black; padding: 8px;">matrix</td>
    <td style="border-left: 2px solid black; padding: 8px;"><code>ful</code></td>
    <td style="border-left: 1px solid black; padding: 8px;">use full gram matrix</td>
  </tr>
  <tr>
    <td style="border-left: 2px solid black; padding: 8px;">hidden</td>
    <td style="border-left: 2px solid black; padding: 8px;"><code>hmf</code></td>
    <td style="border-left: 1px solid black; padding: 8px;"><code>Hidden2MatMLP</code></td>
    <td style="border-left: 1px solid black; padding: 8px;">MLP</td>
    <td style="border-left: 1px solid black; padding: 8px;">matrix</td>
    <td style="border-left: 2px solid black; padding: 8px;"><code>seq</code></td>
    <td style="border-left: 1px solid black; padding: 8px;">use sequence region hidden state</td>
  </tr>
  <tr>
    <td style="border-left: 2px solid black; padding: 8px;"></td>
    <td style="border-left: 2px solid black; padding: 8px;"><code>hma</code></td>
    <td style="border-left: 1px solid black; padding: 8px;"><code>Hidden2MatAtl</code></td>
    <td style="border-left: 1px solid black; padding: 8px;">Attention-Like</td>
    <td style="border-left: 1px solid black; padding: 8px;">matrix</td>
    <td style="border-left: 2px solid black; padding: 8px;"><code>ful</code></td>
    <td style="border-left: 1px solid black; padding: 8px;">use full hidden state</td>
  </tr>
</table>

### Dash Probing Usage
Probe if a position is dash or not.
1 for dash ("-") or 0 for False.

```bash
python -m path_probe config/probing.yaml --task="hdfqtr" --input_type=hidden --probe_dash=True
```

<table>
  <tr>
    <th style="border-left: 2px solid black; padding: 8px;">Input</th>
    <th style="border-left: 2px solid black; padding: 8px;">Option 1</th>
    <th style="border-left: 1px solid black; padding: 8px;">Name</th>
    <th style="border-left: 1px solid black; padding: 8px;">Type</th>
    <th style="border-left: 1px solid black; padding: 8px;">target</th>
    <th style="border-left: 3px solid black; padding: 8px;">Option 2</th>
    <th style="border-left: 1px solid black; padding: 8px;">desc</th>
  </tr>
  
  <tr>
    <td style="border-left: 2px solid black; padding: 8px;">hidden</td>
    <td style="border-left: 2px solid black; padding: 8px;"><code>hdf</code></td>
    <td style="border-left: 1px solid black; padding: 8px;"><code>Hidden2DashMLP</code></td>
    <td style="border-left: 1px solid black; padding: 8px;">MLP</td>
    <td style="border-left: 1px solid black; padding: 8px;">Dash ("-")</td>
    <td style="border-left: 2px solid black; padding: 8px;"><code>seq</code></td>
    <td style="border-left: 1px solid black; padding: 8px;">use sequence region hidden state</td>
  </tr>
  <tr>
    <td style="border-left: 2px solid black; padding: 8px;"></td>
    <td style="border-left: 2px solid black; padding: 8px;"><code>hda</code></td>
    <td style="border-left: 1px solid black; padding: 8px;"><code>Hidden2DashAtl</code></td>
    <td style="border-left: 1px solid black; padding: 8px;">Attention-Like</td>
    <td style="border-left: 1px solid black; padding: 8px;">Dash ("-")</td>
    <td style="border-left: 2px solid black; padding: 8px;"><code>ful</code></td>
    <td style="border-left: 1px solid black; padding: 8px;">use full hidden state</td>
  </tr>
</table>

## `seq_probe.py` 
probes to find target sequence from hidden state of input sequence prompt

### Usage
```bash
python -m align_probe config/probing.yaml --task="pmtsub" --tgt_start_idx=a1_0 --substr_size=3
```

require `tgt_start_idx` & `substr_size` to be filled.

<table>
  <tr>
    <th style="border-left: 2px solid black; padding: 8px;">Option</th>
    <th style="border-left: 1px solid black; padding: 8px;">Name</th>
    <th style="border-left: 1px solid black; padding: 8px;">Type</th>
    <th style="border-left: 1px solid black; padding: 8px;">input</th>
    <th style="border-left: 1px solid black; padding: 8px;">target</th>
  </tr>
  <!-- <tr>
    <td style="border-left: 2px solid black; padding: 8px;"><code>s12a1</code></td>
    <td style="border-left: 1px solid black; padding: 8px;"><code>Hidden2SeqMLP</code></td>
    <td style="border-left: 1px solid black; padding: 8px;">MLP</td>
    <td style="border-left: 1px solid black; padding: 8px;"><code>s1, s2</code></td>
    <td style="border-left: 1px solid black; padding: 8px;">aligned sequence <code>a1</code></td>
  </tr> -->
  <tr>
    <td style="border-left: 2px solid black; padding: 8px;"><code>pmtsng</code></td>
    <td style="border-left: 1px solid black; padding: 8px;"><code>Hidden2SeqMLP</code></td>
    <td style="border-left: 1px solid black; padding: 8px;">MLP</td>
    <td style="border-left: 1px solid black; padding: 8px;"><code>s1, s2</code></td>
    <td style="border-left: 1px solid black; padding: 8px;">single token</td>
  </tr>
  <tr>
    <td style="border-left: 2px solid black; padding: 8px;"><code>pmtsub</code></td>
    <td style="border-left: 1px solid black; padding: 8px;"><code>Hidden2SeqMLP</code></td>
    <td style="border-left: 1px solid black; padding: 8px;">MLP</td>
    <td style="border-left: 1px solid black; padding: 8px;"><code>s1, s2</code></td>
    <td style="border-left: 1px solid black; padding: 8px;">substring in <code>a1</code>or <code>a2</code></td>
  </tr>
  <tr>
    <td style="border-left: 2px solid black; padding: 8px;"><code>pmtall</code></td>
    <td style="border-left: 1px solid black; padding: 8px;"><code>Hidden2SeqMLP</code></td>
    <td style="border-left: 1px solid black; padding: 8px;">MLP</td>
    <td style="border-left: 1px solid black; padding: 8px;"><code>s1, s2</code></td>
    <td style="border-left: 1px solid black; padding: 8px;">entire <code>a1</code>or <code>a2</code></td>
  </tr>
</table>