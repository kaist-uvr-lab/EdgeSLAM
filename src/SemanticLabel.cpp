#include <SemanticLabel.h>

namespace EdgeSLAM {

	SemanticConfidence::SemanticConfidence():conf(0.0), count(0), isthing(false){}
	SemanticConfidence::SemanticConfidence(bool _isthing): conf(0.0), count(0), isthing(_isthing){}
	SemanticConfidence::~SemanticConfidence(){}
	void SemanticConfidence::Add(float f, int c){
		conf = conf + f;
		count += c;
	}

	ObjectLabel::ObjectLabel(){}
	ObjectLabel::~ObjectLabel() {
		LabelCount.Release();
	}
	SemanticLabel::SemanticLabel() {}
	SemanticLabel::~SemanticLabel() {
		LabelCount.Release();
	}

	SemanticConfLabel::SemanticConfLabel():label(-1),maxConf(0.0){}
	SemanticConfLabel::~SemanticConfLabel() {
		LabelConfCount.Release();
	}
	void SemanticConfLabel::Update(int _label, float _conf, bool _bIsThing) {
		SemanticConfidence* pConf = nullptr;
		if (!LabelConfCount.Count(_label)) {
			pConf = new SemanticConfidence(_bIsThing);
		}
		else {
			pConf = LabelConfCount.Get(_label);
		}
		pConf->Add(_conf);
		float val = pConf->conf;
		LabelConfCount.Update(_label, pConf);

		if (val > maxConf) {
			maxConf = val;
			label = _label;
		}
	}
}
