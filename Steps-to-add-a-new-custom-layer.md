#### This page shows a step by step guide about adding a custom layer to [OpenVX Neural Network Extension Library (vx_nn)](https://github.com/GPUOpen-ProfessionalCompute-Libraries/MIVisionX/tree/master/amd_openvx_extensions/amd_nn)

#### Please refer to the [Suggested development workflow](https://github.com/GPUOpen-ProfessionalCompute-Libraries/MIVisionX/wiki/Suggested-development-workflow) before you plan your development.

## 1. Implement your custom layer

Once the implementation is done, put your layer source code under src/ directory.

In addition, add your layer in

* src/kernels.cpp       
* src/kernels.h
* include/vx_amd_nn.h               
* CMakeLists.txt

Now build the MIVisionX library again.

    cd $(MIVisionX_ROOT)/build
    cmake ../
    make
    sudo make install

Once the library builds without errors, now is the time to test your layer.

## 2. Test your layer with gdf

Refer to [runvx](https://github.com/GPUOpen-ProfessionalCompute-Libraries/MIVisionX/tree/master/utilities/runvx#amd-runvx) on testing gdf file with runvx.

Example: 

If you are to test a convolution layer,

1. Find the model with convolution layer and dump the output of convolution layer on different frameworks([caffe](http://caffe.berkeleyvision.org/tutorial/layers/convolution.html), [tensorflow](https://www.tensorflow.org/api_docs/python/tf/nn/convolution), etc)  
2. Run gdf with your implemented convolution layer and dump the output  
3. Compare two outputs using the 'compare' command on runvx

Run several unit tests to make sure it passes on every cases including edge cases.

## 3. Add your layer in the [model compiler](https://github.com/GPUOpen-ProfessionalCompute-Libraries/MIVisionX/tree/master/model_compiler)

Model compiler converts a pre-trained neural-net models (caffe, onnx, nnef) to MIVisionX run-time code for optimized inference. 
Add your layer into the model compiler python code so that your layer can be converted into MIVisionX run-time code.

## 4. Model flow testing

Once you add your layer to the model compiler, test it with pre-trained models that includes your custom layer.

1. Train or get a model that includes your custom layer.
2. Run the model compiler. 

For example, with pre-trained Caffe model,
````
python caffe_to_nnir.py <net.caffeModel> <nnirOutputFolder> --input-dims <n,c,h,w> [--verbose <0|1>]
python nnir_to_openvx.py [OPTIONS] <nnirInputFolder> <outputFolder>
````
3. If the model is compiled without errors, that means your layer is ready to use.

## 5. Create a pull request.

Create a pull request so that it can be merged into MIVisionX.  

Please refer to [Suggested development workflow](https://github.com/GPUOpen-ProfessionalCompute-Libraries/MIVisionX/wiki/Suggested-development-workflow) for creating a pull request.
